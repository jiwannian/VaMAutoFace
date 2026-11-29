"""Reuse installed distributions; resolve missing wheels from a domestic mirror, IDM first."""
from __future__ import annotations

import email
import hashlib
import importlib.metadata
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "runtime/site"
CACHE = ROOT / "runtime/downloads"
IDM = Path("C:/Program Files (x86)/Internet Download Manager/IDMan.exe")
MIRRORS = ("https://mirrors.aliyun.com/pypi/simple/", "https://pypi.org/simple/")


def fetch_text(url):
    with urllib.request.urlopen(url, timeout=45) as response:
        return response.read().decode("utf-8")


def download(url, destination, expected):
    def valid():
        return destination.is_file() and (not expected or hashlib.sha256(destination.read_bytes()).hexdigest() == expected)
    if valid():
        return
    if IDM.is_file():
        # IDM is the preferred downloader. A nonresponding/absent IDM IPC service must not stall setup forever.
        subprocess.Popen([str(IDM), "/d", url, "/p", str(destination.parent), "/f", destination.name, "/n", "/q"],
                         creationflags=subprocess.CREATE_NO_WINDOW)
        for _ in range(20):
            time.sleep(1)
            if valid():
                return
        print("IDM 未在等待时间内完成，使用镜像直连完成缺失下载。")
    temporary = destination.with_suffix(".download")
    sources = [url, url]
    if "mirrors.aliyun.com/pypi/packages/" in url:
        sources.append(url.replace("https://mirrors.aliyun.com/pypi/", "https://files.pythonhosted.org/"))
    for attempt, source in enumerate(sources):
        try:
            with urllib.request.urlopen(source, timeout=90) as response, temporary.open("wb") as output:
                while chunk := response.read(1024*1024):
                    output.write(chunk)
            break
        except OSError:
            if attempt == len(sources)-1:
                raise
            time.sleep(1)
    if expected and hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
        raise RuntimeError("下载文件 SHA256 校验失败: " + destination.name)
    temporary.replace(destination)


def installed(requirement):
    for distribution in importlib.metadata.distributions(path=[str(SITE)]):
        if canonicalize_name(distribution.metadata["Name"]) == canonicalize_name(requirement.name):
            return requirement.specifier.contains(distribution.version)
    try:
        return requirement.specifier.contains(importlib.metadata.version(requirement.name))
    except importlib.metadata.PackageNotFoundError:
        return False


def resolve(requirement):
    supported = {tag: index for index, tag in enumerate(sys_tags())}
    for mirror in MIRRORS:
        try:
            index = mirror + canonicalize_name(requirement.name) + "/"
            html = fetch_text(index)
            choices = []
            for link in re.findall(r'href=["\']([^"\']+)', html):
                link = link.replace("&amp;", "&")
                url = urllib.parse.urljoin(index, link)
                filename = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1])
                if not filename.endswith(".whl"):
                    continue
                try:
                    name, version, _, tags = parse_wheel_filename(filename)
                except ValueError:
                    continue
                rank = min((supported[t] for t in tags if t in supported), default=10**9)
                if rank < 10**9 and requirement.specifier.contains(version) and not version.is_prerelease:
                    choices.append((version, -rank, filename, url))
            if not choices:
                continue
            _, _, filename, url = max(choices)
            expected = urllib.parse.parse_qs(urllib.parse.urlsplit(url).fragment).get("sha256", [""])[0]
            return filename, url.split("#", 1)[0], expected
        except (OSError, ValueError):
            continue
    raise RuntimeError("找不到适用于本机 Python 的 wheel: " + str(requirement))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    SITE.mkdir(parents=True, exist_ok=True)
    queue = [Requirement(line) for line in (ROOT / "requirements.txt").read_text().splitlines() if line.strip()]
    chosen, files = {}, []
    while queue:
        requirement = queue.pop(0)
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(requirement.name)
        if name in chosen:
            if not requirement.specifier.contains(chosen[name]):
                raise RuntimeError("依赖版本约束冲突: " + name)
            continue
        if installed(requirement):
            print("复用 " + requirement.name)
            continue
        filename, url, expected = resolve(requirement)
        destination = CACHE / filename
        print("下载 " + filename)
        download(url, destination, expected)
        with zipfile.ZipFile(destination) as archive:
            metadata_path = next(x for x in archive.namelist() if x.endswith(".dist-info/METADATA"))
            metadata = email.message_from_bytes(archive.read(metadata_path))
            chosen[name] = metadata["Version"]
            queue.extend(Requirement(item) for item in metadata.get_all("Requires-Dist", []))
        files.append(str(destination))
    if files:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                               "--upgrade", "--target", str(SITE), *files])
    print("依赖检查完成；没有修改全局 Python 环境。")


if __name__ == "__main__":
    main()
