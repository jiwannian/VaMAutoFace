"""Measurements use fixed reviewed pixel traces, not fitted landmarks."""
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

REVIEW = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/Review-Face.py'))
compare = REVIEW['compare_view']
METRIC = {'line': 'upper', 'lower_line': 'lower', 'reference_span': 'corners',
          'kind': 'matched_section_height_ratio', 'fraction': .40}


def lip():
    return {'corners': np.array([[20., 80.], [100., 80.]]),
            'upper': np.array([[20.,80.],[60.,60.],[100.,80.]]),
            'lower': np.array([[20.,80.],[56.,103.],[76.,95.],[100.,80.]])}


def test_sections_compare_the_same_fraction_despite_roll_scale_or_different_extrema():
    reference = lip()
    transformed = {key: 1.6*(value@np.array([[.8,.6],[-.6,.8]]))+[80,45] for key,value in reference.items()}
    result = compare(reference, transformed, {'section': METRIC})['section']
    assert result['reference_ratio'] == pytest.approx((16+23*32/36)/80)
    assert result['relative_error'] == pytest.approx(0.)
    transformed['lower'] += [-6.,8.]
    result = compare(reference, transformed, {'section': METRIC})['section']
    assert result['relative_error'] > .1 and not result['within_10_percent']
    assert result['signed_relative_error'] == pytest.approx(result['relative_error'])


def test_incomplete_or_folded_pixel_trace_is_not_zero_error():
    reference = lip()
    incomplete = {**reference, 'upper': np.array([[60.,60.],[100.,80.]])}
    folded = {**reference, 'upper': np.array([[20.,80.],[60.,60.],[35,65.],[100.,80.]])}
    for render in (incomplete, folded):
        result = compare(reference, render, {'section': METRIC})['section']
        assert result == {'state':'not_measurable','missing_section':'render','fraction':.40}


def test_markup_preview_normalizes_embedded_icc_without_changing_pixel_coordinates():
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('LAB'))
    photo = Image.new('LAB', (5, 3), (145, 12, 6))
    photo.info['icc_profile'] = profile.tobytes()
    expected = ImageCms.profileToProfile(photo, profile, REVIEW['DISPLAY_PROFILE'], outputMode='RGB')
    converted = REVIEW['review_rgb'](photo)
    assert converted.size == photo.size
    assert converted.tobytes() == expected.tobytes()
    untagged = Image.new('RGB', (5, 3), (123, 98, 85))
    assert REVIEW['review_rgb'](untagged).tobytes() == untagged.tobytes()
