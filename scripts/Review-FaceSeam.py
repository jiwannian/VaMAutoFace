"""Measure the visible Face/Neck material join in fixed-camera VaM A/B renders.

Uses the actual rendered mesh to locate the join, not the jaw silhouette, UV
palette scores, or the photo model. These are render RGB jumps, not calibrated
reference-skin measurements. Both stages must be from the same capture.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from autoface.seams import edge_distances, visible_seam_samples
from autoface.textures import sample_bilinear


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def color_jumps(image, points):
    pixels = np.asarray(image, dtype=float)
    skin = sample_bilinear(pixels, *points[:,0].T)
    neck = sample_bilinear(pixels, *points[:,2].T)
    return np.linalg.norm(skin-neck, axis=1)


def estimated_edge_step(image, points):
    """With equal 2.25/4.5px offsets, remove a first-order slope on each side."""
    return edge_distances(image, points)


def summarize(values):
    return {'median_rgb_distance': float(np.median(values)), 'p90_rgb_distance': float(np.percentile(values, 90))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--render', type=Path, required=True, help='The control render directory from Check-Preset')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.is_absolute():
        args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    scene = read(args.scene)
    native = args.render/'rendered_head_vertices.json'
    observed = read(native)['vertices']
    comparison = args.render/'capture_cameras.json'
    report = {'authority': 'fixed-light render RGB, not calibrated skin colour', 'colour_calibrated': False,
              'scene_sha256': sha256(args.scene.read_bytes()).hexdigest(),
              'rendered_vertices_sha256': sha256(native.read_bytes()).hexdigest(),
              'cameras_sha256': sha256(comparison.read_bytes()).hexdigest(), 'views': {}}
    for view, camera in read(comparison).items():
        files = {stage: args.render/'aligned'/f'{stage}_{view}.png' for stage in ('skin_before_seam','skin')}
        if not all(f.is_file() for f in files.values()):
            report['views'][view] = {'state': 'missing_same_camera_pair'}
            continue
        frames = {}
        for stage, path in files.items():
            with Image.open(path) as f:
                frames[stage] = f.convert('RGB')
        before, after = frames.values()
        if before.size != after.size:
            raise ValueError('A/B frames have different dimensions')
        points, welded_edges = visible_seam_samples(scene, observed, camera, before.size)
        stats = {'candidate_welded_edges': welded_edges, 'visible_pairs': len(points),
                 'image_sha256': {stage: sha256(path.read_bytes()).hexdigest() for stage, path in files.items()}}
        if len(points) < 8:
            report['views'][view] = {**stats, 'state': 'insufficient_visible_material_join'}
            continue
        for stage, picture in frames.items():
            stats[stage] = summarize(color_jumps(picture, points))
        band_points, _ = visible_seam_samples(scene, observed, camera, before.size, distances=(2.25, 4.5))
        edge_step = {'visible_pairs': len(band_points), 'distances_px': [2.25, 4.5],
                     'authority': 'local RGB intercept estimate; not albedo or scene-calibrated color'}
        if len(band_points) >= 8:
            for stage, picture in frames.items():
                edge_step[stage] = summarize(estimated_edge_step(picture, band_points))
        else:
            edge_step['state'] = 'insufficient_visible_bands'
        report['views'][view] = {**stats, 'slope_adjusted_edge': edge_step,
                                 'state': 'measured_uncalibrated_render_only'}
        # Show the verified probe locations, not a guessed line on the chin.
        shown = after.copy(); draw = ImageDraw.Draw(shown)
        for a, b, c in points:
            draw.line([tuple(a),tuple(c)], fill='#64e3fb', width=1)
            draw.ellipse((b[0]-1,b[1]-1,b[0]+1,b[1]+1), fill='#ffdb66')
        shown.save(args.output/f'seam_points_{view}.png')
    (args.output/'seam-render-comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
