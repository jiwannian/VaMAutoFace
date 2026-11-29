from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from autoface.models import Cosmetic, FaceObservation, Point
from autoface.vermilion import corroborate_vermilion
from autoface.visibility import raster_polygons


def portrait(roll=0., *, grayscale=False):
    width, height = 800, 550
    center = np.array([400.0, 310.0]); angle = np.radians(roll)
    a = np.array([np.cos(angle), np.sin(angle)])
    b = a[::-1]*[-1., 1.]
    span = 198.
    corners = np.array([center-.5*span*a, center+.5*span*a])/height
    y, x = np.mgrid[:height,:width]
    position = np.stack((x,y),axis=-1)-center
    distance = position@b/span
    paint = ((distance >= -.183) & (distance <= .191) & (abs(position@a)/span < .4))
    values = np.where(paint[...,None], [160., 64., 76.], [188.,146.,128.])
    # Add light variation without introducing a color edge at the aimed result.
    values *= (.87+.14*x/width)[...,None]
    if grayscale:
        values = np.repeat((values @ [.2126,.7152,.0722])[...,None],3,axis=2)
    return Image.fromarray(np.uint8(values)), corners


def profile():
    rows = (.35, .40, .50, .60, .65)
    return {'samples': [[p,.46] for p in rows], 'edges':[[p,-.22,.24] for p in rows]}


def test_paired_clear_sections_can_contract_instead_of_copying_model_overshoot():
    obs = FaceObservation(face_count=1, usable=True)
    prior = profile()
    for roll in (0., -21., 17.):
        image, corners = portrait(roll)
        refined = corroborate_vermilion(prior, image, obs, corners)
        assert refined['pixel_refined_sections'] == [p for p,_ in prior['samples']]
        np.testing.assert_allclose(np.array(refined['edges'])[:,1:],[[-.183,.191]]*5, atol=.013)
        np.testing.assert_allclose(np.array(refined['samples'])[:,1],[.374]*5, atol=.022)
    assert prior == profile()  # Saved analysis and targets are not mutated by the probe.


def test_unreliable_chroma_does_not_broaden_or_shrink_the_traced_outline():
    image, corners = portrait(grayscale=True)
    assert corroborate_vermilion(profile(), image, FaceObservation(face_count=1, usable=True), corners) == profile()
    image, corners = portrait()
    assert corroborate_vermilion(profile(), image.resize((80,55)), FaceObservation(face_count=1, usable=True), corners) == profile()


def test_lip_corroboration_rejects_blocked_collar_and_does_not_borrow_other_sections():
    image, corners = portrait()
    p = [Point(x=x,y=y) for x,y in ((.492,.458),(.508,.458),(.508,.51),(.492,.51))]
    obs = FaceObservation(face_count=1, usable=True, occlusions=[p])
    prior = profile(); saved = deepcopy(prior)
    result = corroborate_vermilion(prior, image, obs, corners)
    assert result['edges'][2][1] == prior['edges'][2][1]
    assert result['edges'][2][2] < prior['edges'][2][2]
    assert result['edges'][1][1] > prior['edges'][1][1]
    changed = np.array(image)
    changed[raster_polygons(image.size, [p]) > 0] = [225,6,174]
    assert corroborate_vermilion(prior, Image.fromarray(changed), obs, corners) == result
    assert prior == saved


@pytest.mark.parametrize('roll', [0., 21.])
def test_wide_asymmetric_profile_needs_coherent_clear_pigment_edges(roll):
    from autoface.geometry import visible_vermilion_profile

    w, h = 800, 550
    angle = np.radians(roll)
    origin = np.array([305., 295.]); axis = 202.*np.array([np.cos(angle), np.sin(angle)])
    normal = axis[::-1]*[-1., 1.]
    span = (.18, .35, .4, .5, .6, .65, .82)
    upper = (-.071, -.085, -.105, -.145, -.174, -.182, -.170)
    lower = (.12, .17, .188, .222, .242, .251, .238)

    def points(xs, ys):
        coords = origin+np.asarray(xs)[:, None]*axis+np.asarray(ys)[:, None]*normal
        return [Point(x=x/(w-1), y=y/(h-1)) for x, y in coords]

    obs = FaceObservation(face_count=1, usable=True, cosmetics=[
        Cosmetic(kind='lip', color='#ab4154', opacity=.8, confidence=.94,
                 polygon=points([0., *span, 1., .88, .12], [0., *edge, 0., split, split]))
        for edge, split in ((upper, -.016), (lower, .012))])
    y, x = np.mgrid[:h, :w]; relative = np.stack((x,y), axis=-1)-origin
    fraction, cross = (relative @ vector/(axis @ axis) for vector in (axis, normal))
    inside = ((cross >= np.interp(fraction, span, upper)) & (cross <= np.interp(fraction, span, lower))
              & (fraction > .10) & (fraction < .91))
    pixels = np.where(inside[..., None], [160,64,76], [188,146,128]).astype(np.uint8)
    image = Image.fromarray(pixels)
    ends = np.array([origin, origin+axis])/[w-1,h-1]*[w/h,1.]
    measure = lambda image: visible_vermilion_profile(obs, ends, w/h, .36, photo=image)
    assert measure(None) is None
    assert measure(image.convert('L').convert('RGB')) is None
    result = measure(image)
    assert len(result['samples']) == 5
    assert len(result['pixel_supported_sections']) >= 3
    assert 'pixel_edge_insets' not in result  # Confirmation is not the same as an inward correction.
    obs.occlusions = [points([.38, .42, .42, .38], [-.3, -.3, .37, .37])]
    assert measure(image) is None  # A missing strip cannot be bridged to manufacture support.


def test_rim_registration_transfers_signed_outer_edges_without_changing_the_corners():
    from autoface.textures import lip_rim_registration

    rim = np.array([[.38,.57], [.48,.55], [.56,.55], [.64,.57], [.56,.63], [.48,.63]])
    points = {'mouth_right': Point(x=.38, y=.57), 'mouth_left': Point(x=.64, y=.57)}
    obs = FaceObservation(face_count=1, usable=True, landmarks=points)
    profile = {'samples': [[fraction,.32] for fraction in (.35,.5,.65)],
               'edges': [[fraction,-.105,.215] for fraction in (.35,.5,.65)]}
    term = ['front','lip_top','lip_bottom',[0.,1.],.1,list(range(len(rim))),[0,3,profile]]
    warp = lip_rim_registration(rim, [term], 'front', obs, 1.)
    compare = np.array([[.51,.55],[.51,.63],[.38,.57],[.64,.57],[.51,.30]])
    registered = compare+warp(compare, np.zeros_like(compare))
    assert registered[:2,1] == pytest.approx([.57-.105*.26,.57+.215*.26])
    np.testing.assert_allclose(registered[2:], compare[2:])
    obs.occlusions = [[Point(x=x,y=y) for x,y in ((.46,.56),(.51,.56),(.51,.58),(.46,.58))]]
    assert lip_rim_registration(rim, [term], 'front', obs, 1.) is None


def test_lip_footprint_only_shrinks_where_neighbouring_edges_agree():
    from autoface.textures import trim_lip_footprint

    mask = np.zeros((201, 301), dtype=bool)
    mask[77:126,60:241] = True
    mask[100,145:150] = False  # Existing obstruction can never be filled.
    corners = [[.20,.50],[.80,.50]]
    rows = np.array([[.35,-.08,.10],[.40,-.08,.10],[.50,-.08,.10],[.65,-.08,.10]])
    profile = {'edges': rows.tolist(), 'pixel_edge_insets': [[0.,.04]]*4}
    trimmed = trim_lip_footprint(mask, profile, corners)
    assert not np.any(trimmed & ~mask)
    assert mask[123,138] and not trimmed[123,138]
    assert trimmed[110,138] and trimmed[123,168]
    assert trimmed[80,138] == mask[80,138]  # No corroboration on the upper edge.
