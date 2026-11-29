"""Recoverable management of this plugin's native hair files only."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import threading

from .jobs import atomic_json


class HairLibrary:
    suffixes = ('.vam', '.vaj', '.vab', '.jpg', '.jpeg', '.png')

    def __init__(self, game: Path):
        self.game = game.resolve()
        self.root = self.game/'Custom/Hair/Female/VaMAutoFace'
        self.trash = self.game/'Saves/PluginData/VaMAutoFace/hair_trash'
        self.lock = threading.RLock()

    def safe(self, path: Path, root: Path) -> Path:
        # Reject links/junctions even if their destination is still inside VaM.
        if (not path.is_relative_to(root) or not path.resolve().is_relative_to(root.resolve())
                or not root.resolve().is_relative_to(self.game)):
            raise ValueError('发型路径超出插件资源目录')
        for parent in (path, *path.parents):
            if parent == self.game:
                break
            if parent.exists() and (parent.is_symlink() or parent.resolve() != parent):
                raise ValueError('不管理链接或重定向目录中的发型')
        return path

    @staticmethod
    def read(path):
        if path.stat().st_size > 8_000_000:
            raise ValueError('发型元数据过大')
        return json.loads(path.read_text(encoding='utf-8-sig'))

    @staticmethod
    def digest(path):
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                value.update(chunk)
        return value.hexdigest()

    def asset(self, path, *, hash_files=True):
        self.safe(path, self.root)
        metadata = self.read(path)
        if not isinstance(metadata, dict):
            raise ValueError('发型元数据必须是 JSON 对象')
        uid = metadata.get('uid', '')
        if (metadata.get('itemType') != 'HairFemale' or metadata.get('creatorName') != 'VaMAutoFace'
                or not isinstance(uid, str) or not uid.startswith('VaMAutoFace_')):
            raise ValueError('该资源不是插件生成的女性发型')
        relative = path.relative_to(self.game).as_posix()
        files = []
        for suffix in self.suffixes:
            member = self.safe(path.with_suffix(suffix), self.root)
            if member.is_file():
                row = {'name':member.name,'size':member.stat().st_size}
                if hash_files:
                    row['sha256'] = self.digest(member)
                files.append(row)
        fingerprint = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
        return {'id':hashlib.sha256(relative.casefold().encode()).hexdigest()[:24],
                'native_path':relative,'uid':uid,'name':str(metadata.get('displayName') or path.stem)[:180],
                'created_at':datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),
                'bytes':sum(f['size'] for f in files),'files':files,'fingerprint':fingerprint,
                'complete':all(path.with_suffix(s).is_file() for s in self.suffixes[:3]),'state':'available'}

    def assets(self):
        values = []
        if not self.root.exists():
            return values
        self.safe(self.root, self.root)
        for path in self.root.rglob('*.vam'):
            try:
                values.append(self.asset(path, hash_files=False))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(values,key=lambda v:v['created_at'],reverse=True)

    def journal_path(self, operation_id):
        if not isinstance(operation_id,str) or not re.fullmatch('[a-f0-9]{32}',operation_id):
            raise ValueError('发型删除记录标识无效')
        return self.safe(self.trash/operation_id/'manifest.json',self.trash)

    def references(self, native_path):
        wanted = (self.game/native_path).resolve()
        root = self.game/'Custom/Atom/Person/Appearance/VaMAutoFace'
        result = []
        for path in root.glob('*.autoface.json'):
            try:
                value = self.read(path)
                link = value.get('hair',{}).get('native_path') or value.get('native_hair_path')
                if link and (self.game/Path(link.replace('\\','/'))).resolve() == wanted:
                    result.append(path.name)
            except (OSError, ValueError, AttributeError, TypeError):
                continue
        return result

    def paths(self, record):
        asset = record['asset']; native = self.safe(self.game/asset['native_path'], self.root)
        folder = self.journal_path(record['operation_id']).parent
        pairs = []
        for row in asset['files']:
            name = row['name']
            if name != native.with_suffix(Path(name).suffix).name or Path(name).suffix not in self.suffixes:
                raise ValueError('删除记录包含异常文件名')
            pairs.append((self.safe(native.parent/name,self.root),self.safe(folder/name,self.trash),row))
        return pairs

    def recover(self):
        # Interrupted moves are completed back toward the pre-operation state.
        if not self.trash.exists():
            return
        for path in self.trash.glob('*/manifest.json'):
            self.safe(path,self.trash)
            record = self.read(path)
            if record.get('state') in {'deleting','restoring'}:
                deleting = record['state'] == 'deleting'
                pairs = self.paths(record)
                for live, archived, row in reversed(pairs) if deleting else pairs:
                    source, target = (archived,live) if deleting else (live,archived)
                    if source.exists() and target.exists():
                        raise ValueError('中断操作的原路径发生冲突，未覆盖文件')
                    if not source.exists() and not target.exists():
                        raise ValueError('中断操作的资源缺失，请保留恢复目录')
                    if source.exists() and not target.exists():
                        if self.digest(source) != row['sha256']:
                            raise ValueError('中断操作的资源已被修改，请保留恢复目录')
                        target.parent.mkdir(parents=True,exist_ok=True); source.rename(target)
                record['state'] = 'restored' if deleting else 'deleted'
                atomic_json(path,record)

    def list(self):
        with self.lock:
            self.recover()
            deleted = []
            for path in self.trash.glob('*/manifest.json'):
                self.safe(path,self.trash); record = self.read(path)
                if record.get('state') == 'deleted':
                    deleted.append({**record['asset'],'state':'deleted','operation_id':record['operation_id'],
                                    'deleted_at':record['deleted_at']})
            available = self.assets()
            # Keep the bridge response bounded; the UI can still search all IDs
            # through explicit details. Normal libraries are far below this cap.
            if len(available)+len(deleted) > 1500:
                raise ValueError('发型资源超过 1500 项，请先整理恢复目录')
            compact = lambda item: {k:v for k,v in item.items() if k not in {'files','presets','fingerprint'}}
            return {'items':[compact(v) for v in available],
                    'deleted':[compact(v) for v in sorted(deleted,key=lambda v:v['deleted_at'],reverse=True)]}

    def detail(self, identifier):
        with self.lock:
            self.recover()
            matches = [a for a in self.assets() if a['id'] == identifier]
            if len(matches) != 1:
                raise ValueError('发型不存在或已删除，请刷新列表')
            asset = self.asset(self.game/matches[0]['native_path'])
            return {**asset, 'presets':self.references(asset['native_path'])}

    def delete(self, identifier, fingerprint, operation_id):
        with self.lock:
            manifest = self.journal_path(operation_id)
            self.recover()
            if manifest.exists():
                record = self.read(manifest)
                if record['asset']['id'] != identifier or record['asset']['fingerprint'] != fingerprint:
                    raise ValueError('删除记录与选择的发型不一致')
                return record
            asset = self.detail(identifier)
            if asset['fingerprint'] != fingerprint:
                raise ValueError('发型文件在确认后发生变化，请刷新后重试')
            record = {'version':1,'operation_id':operation_id,'asset':asset,'state':'deleting',
                      'deleted_at':datetime.now(timezone.utc).isoformat()}
            atomic_json(manifest,record)
            try:
                # Hide metadata first, leaving no newly loadable partial asset.
                for live, archived, _ in self.paths(record):
                    live.rename(archived)
                record['state'] = 'deleted'; atomic_json(manifest,record)
            except OSError:
                self.recover()
                raise ValueError('发型文件正在被占用；本次删除已回滚') from None
            return record

    def restore(self, operation_id):
        with self.lock:
            self.recover()
            manifest = self.journal_path(operation_id)
            record = self.read(manifest)
            if record['state'] == 'restored':
                return record
            if record['state'] != 'deleted':
                raise ValueError('发型删除记录未完成')
            pairs = self.paths(record)
            for live, archived, row in pairs:
                if live.exists():
                    raise ValueError('原路径已有文件，恢复不会覆盖现有资源')
                if not archived.is_file() or self.digest(archived) != row['sha256']:
                    raise ValueError('恢复目录中的文件缺失或已改变')
            record['state'] = 'restoring'; atomic_json(manifest,record)
            try:
                # Native metadata last, so only complete assets are indexed.
                for live, archived, _ in reversed(pairs):
                    live.parent.mkdir(parents=True,exist_ok=True); archived.rename(live)
                record['state'] = 'restored'; atomic_json(manifest,record)
            except OSError:
                self.recover()
                raise ValueError('恢复文件失败，资源已保留在恢复目录') from None
            return record
