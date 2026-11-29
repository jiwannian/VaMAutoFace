"""Score independent pixel markups on the supplied reference and VaM plates.

An operator draws lines on the actual images; this script never reads the
model's observations, fitted landmarks, or selection scores. See the saved
example for the JSON shape. Missing/occluded marks are not zero error.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageOps


DISPLAY_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))


def review_rgb(image):
    """Use the embedded display encoding for comparisons, not as calibration."""
    oriented = ImageOps.exif_transpose(image)
    profile = oriented.info.get('icc_profile')
    if not profile:
        return oriented.convert('RGB')
    return ImageCms.profileToProfile(oriented, ImageCms.ImageCmsProfile(BytesIO(profile)),
                                     DISPLAY_PROFILE, outputMode='RGB')


def load_marked_image(root, entry):
    path = (root/entry['image']).resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry['sha256']:
        raise ValueError(f'Markup does not match the actual image: {path}')
    with Image.open(path) as original:
        rgb = review_rgb(original)
    lines = {}
    for name, coords in entry['lines'].items():
        pts = np.asarray(coords, dtype=float)
        if (pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.isfinite(pts).all()
                or (pts < 0).any() or (pts >= rgb.size).any()
                or (np.linalg.norm(np.diff(pts, axis=0), axis=1) <= 0).any()):
            raise ValueError(f'Invalid pixel polyline {name}: {path}')
        lines[name] = pts
    return path, rgb, lines


def width_and_axis(points):
    offset = points[-1]-points[0]
    width = float(np.linalg.norm(offset))
    if width < 3:
        raise ValueError('Reference width under 3 pixels is too small to measure')
    axis = offset/width
    return width, axis, np.array([-axis[1], axis[0]])


def measure(lines, metric):
    points = lines[metric['line']]
    width, along, across = width_and_axis(lines[metric['reference_span']])
    kind = metric['kind']
    if kind == 'span_ratio':
        value = np.linalg.norm(points[-1]-points[0])/width
    elif kind == 'height_ratio':
        value = abs((points[-1]-points[0]) @ across)/width
    elif kind == 'trace_length_ratio':
        value = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()/width
    else:
        raise ValueError('Unknown metric: '+kind)
    if not np.isfinite(value) or value <= 0:
        raise ValueError('Nonpositive marked proportion: '+metric['line'])
    return float(value)


def resample(points, count=48):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.column_stack([np.interp(np.linspace(0., arc[-1], count), arc, points[:, i]) for i in range(2)])


def normalize_trace(points, anchor):
    width, along, across = width_and_axis(anchor)
    return resample((points-anchor[0]) @ np.column_stack([along, across])/width)


def section_edge(points, chord, fraction):
    """Intersect a traced open edge with a fixed perpendicular mouth section."""
    width, along, across = width_and_axis(chord)
    local = (points-chord[0]) @ np.column_stack([along, across])/width
    x, y = local.T
    hit = (np.minimum(x[:-1], x[1:]) <= fraction) & (fraction < np.maximum(x[:-1], x[1:]))
    # A folded, detached or missing trace does not measure this section.
    if np.count_nonzero(hit) != 1 or np.any((x[:-1] == x[1:]) & np.isclose(x[:-1], fraction, atol=1e-8)):
        return None
    i = np.flatnonzero(hit)[0]
    return float(y[i]+(y[i+1]-y[i])*(fraction-x[i])/(x[i+1]-x[i]))


def compare_section(reference, render, metric):
    fraction = float(metric['fraction'])
    if not 0. < fraction < 1.:
        raise ValueError('Section fraction must be inside the marked mouth')
    values = {}
    for name, lines in (('reference', reference), ('render', render)):
        chord = lines[metric['reference_span']]
        top = section_edge(lines[metric['line']], chord, fraction)
        bottom = section_edge(lines[metric['lower_line']], chord, fraction)
        if top is None or bottom is None or bottom <= top:
            return {'state': 'not_measurable', 'missing_section': name, 'fraction': fraction}
        values[name] = (top, bottom)
    a, b = (bottom-top for top,bottom in values.values())
    signed_error = b/a-1.
    error = abs(signed_error)
    return {'fraction': fraction, 'reference_ratio': a, 'render_ratio': b, 'relative_error': error,
            'signed_relative_error': signed_error,
            'within_10_percent': error <= .10+1e-12, 'marked_edge_offsets_of_mouth_width': values}


def compare_view(reference, render, spec):
    result = {}
    for name, metric in spec.items():
        keys = (metric['line'], metric['reference_span'])
        if metric['kind'] == 'matched_section_height_ratio':
            keys += (metric['lower_line'],)
        absent = {source: [key for key in keys if key not in lines]
                  for source, lines in (('reference', reference), ('render', render))}
        if any(absent.values()):
            result[name] = {'state': 'not_measurable', 'missing': absent}
            continue
        if metric['kind'] == 'matched_section_height_ratio':
            result[name] = compare_section(reference, render, metric)
        elif metric['kind'] == 'trace_gap':
            a, b = [normalize_trace(lines[keys[0]], lines[keys[1]]) for lines in (reference, render)]
            distances = np.linalg.norm(a[:, None]-b[None, :], axis=2)
            extents = np.r_[distances.min(0), distances.min(1)]
            result[name] = {'symmetric_p50_of_span': float(np.median(extents)),
                            'symmetric_p90_of_span': float(np.percentile(extents, 90)),
                            'authority': 'marked_polyline_not_photo_color_or_pixel_iou'}
        else:
            a, b = measure(reference, metric), measure(render, metric)
            error = abs(b/a-1.)
            result[name] = {'reference_ratio': a, 'render_ratio': b, 'relative_error': error,
                            'within_10_percent': error <= .10+1e-12}
    return result


def mark_crop(image, lines, names, box, size):
    x0,y0,x1,y1 = box
    assert 0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height
    pane = image.crop(box)
    factor = min(size[0]/pane.width, size[1]/pane.height)
    pane = pane.resize(tuple(round(side*factor) for side in pane.size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(pane)
    palette = ('#6af0fa', '#ffdb74', '#fb85af', '#c6e988', '#caa3ff')
    for i, name in enumerate(names):
        if name not in lines:
            continue
        points = list(map(tuple, (lines[name]-[x0,y0])*factor))
        draw.line(points, fill=palette[i % len(palette)], width=2, joint='curve')
        for x,y in (points[0], points[-1]):
            draw.ellipse((x-2,y-2,x+2,y+2), fill=palette[i % len(palette)])
    return pane


def panel(case, records, path):
    width, height = 360, 238
    sheet = Image.new('RGB', (width*len(records), height), '#18222d')
    draw = ImageDraw.Draw(sheet)
    for column, (label, (_, image, lines)) in enumerate(records):
        draw.text((column*width+10, 8), label, fill='white')
        crop = case['crops'][label]
        im = mark_crop(image, lines, case['overlay'], crop, (width-12, height-36))
        sheet.paste(im, (column*width+(width-im.width)//2, 29+(height-36-im.height)//2))
    sheet.save(path, icc_profile=DISPLAY_PROFILE.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--marks',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads(args.marks.read_text(encoding='utf-8-sig'))
    if spec['version'] != 1:
        raise ValueError('Unknown markup version')
    root = args.marks.resolve().parent
    args.output.mkdir(exist_ok=True, parents=True)
    observations = {}
    for view, case in spec['cases'].items():
        if not view.replace('_','').isalnum():
            raise ValueError('Unsafe case name')
        records = [(label,load_marked_image(root, item)) for label,item in case['images'].items()]
        if records[0][0] != 'Reference' or len(records) < 2:
            raise ValueError('Each case needs one Reference followed by at least one captured render')
        observations[view] = {label: compare_view(records[0][1][2], x[2], case['metrics']) for label,x in records[1:]}
        panel(case, records, args.output/(view+'.png'))
    (args.output/'markup-comparison.json').write_text(json.dumps({
        'authority': spec['authority'], 'marked_inputs_sha256': hashlib.sha256(args.marks.read_bytes()).hexdigest(),
        'method': 'local ratios, or bidirectional trace distances normalized by the same annotated local span',
        'display_encoding': 'embedded ICC to sRGB; untagged render assumed sRGB; not scene calibration',
        'color_calibrated': False, 'readiness_is_not_acceptance': True,
        'results': observations}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
