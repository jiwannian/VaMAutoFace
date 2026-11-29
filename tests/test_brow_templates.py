from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from autoface.brows import (BrowChart, BrowEvidence, SIDES, SPACING, clear_medial_brow, clipped_tail_handoff, combine_brows, paired_tail_cleanup, retained_columns,
                            retention_weights, tail_join_offsets, taper_clipped_tail, written_columns)
from autoface.models import Cosmetic, FaceObservation, Point, RegionEvidence
from autoface.textures import (align_native_brow_tails, brow_uv_pixels, collect_brow_observations,
                               native_brow_tile, retain_brow_decal, split_native_brow_ink)


SHAPE = (18, 44)


def trace(view, *parts, height=8, quality=1.):
    alpha = np.zeros(SHAPE, dtype=np.float32)
    clear = np.zeros(SHAPE, dtype=bool)
    for start, stop in parts:
        alpha[height-1:height+2, start:stop] = np.array([.14, .55, .18])[:, None]
        clear[:, start:stop] = True
    return BrowEvidence(view, alpha, np.broadcast_to([82., 50., 41.], (*SHAPE, 3)), clear, np.full(SHAPE[1], quality))


def test_visible_same_side_wins_over_mirror_on_a_hair_cut_tail():
    evidence = {'left': [trace('front', (7, 38))], 'right': [trace('front', (7, 24)), trace('right', (24, 38), height=10)]}
    template = combine_brows(evidence, SHAPE)
    assert template.paired_columns == 31
    assert template.sources['right']['measured_columns'] == {'front': 17, 'right': 14}
    assert template.sources['right']['mirrored_columns'] == 0
    # A fractional row shift spreads the peak across adjacent texels. The
    # integrated pigment, unlike one sample, is conserved by that alignment.
    assert abs(float(template.alpha[:, 33].sum())-.87) < 1e-5
    # Main trace stays in the same canonical layout if the side view is
    # unavailable, but provenance for the tail is now explicitly mirrored.
    evidence['right'].pop()
    mirrored = combine_brows(evidence, SHAPE)
    np.testing.assert_allclose(mirrored.alpha, combine_brows({'left': evidence['left']}, SHAPE).alpha, atol=1e-7)
    assert mirrored.sources['right']['measured_columns'] == {'front': 17}
    assert mirrored.sources['right']['mirrored_columns'] == 14
    assert mirrored.supported_columns['left'].tolist() == mirrored.supported_columns['right'].tolist()


def test_both_occluded_preserve_gap_not_synthetic_pigment_and_keep_direct_with_veto():
    a, b = trace('front', (6, 20)), trace('front', (7, 24), (27, 34))
    # Even a model mark underneath an occluder must not become evidence.
    a.alpha[:, 24:27] = .68
    template = combine_brows({'left': [a], 'right': [b]}, SHAPE)
    assert not np.any(template.alpha[:, 24:27])
    for side in SIDES:
        assert retained_columns(template, side, template.supported_columns[side])[24:27].all()
    assert combine_brows({'left': [trace('front')], 'right': [trace('right')]}, SHAPE) is None
    veto = combine_brows({'left': [a], 'right': [b]}, SHAPE, no_fill={'left'})
    assert veto.sources['left']['measured_columns'] == {'front': 14}
    assert veto.sources['left']['mirrored_columns'] == 0
    assert veto.supported_columns['left'][19] and not veto.supported_columns['left'][22]
    assert veto.supported_columns['right'][22]


def test_clear_tip_without_pigment_can_replace_old_brow_but_a_clipped_tip_cannot():
    a = trace('front', (5, 28))
    before = combine_brows({'left': [a]}, SHAPE)
    a.fully_observed = np.ones(SHAPE[1], dtype=bool)
    after = combine_brows({'left': [a]}, SHAPE)
    assert retained_columns(before, 'left', before.supported_columns['left'])[29]
    assert not retained_columns(after, 'left', after.supported_columns['left'])[29]
    # Clear-skin evidence is not pigment to mirror to another side.
    assert retained_columns(after, 'right', after.supported_columns['right'])[29]
    assert not after.alpha[:, 29].any()


def test_one_template_is_rasterized_at_own_native_uvs_not_mirrored_photo_pixels():
    size = 160
    x = .020 + SPACING*np.arange(SHAPE[1]); y = .060 + SPACING*np.arange(SHAPE[0])
    left = np.array([[-x[0], y[0], .077], [-x[-1], y[0], .076], [-x[0], y[-1], .077], [-x[-1], y[-1], .076]])
    right = left.copy(); right[:, 0] *= -1.; right[:, 2] -= .0014
    v = np.r_[left, right]
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]])
    uv = np.array([[10,70],[63,70],[10,37],[63,37],[113,105],[145,99],[110,136],[146,130]])
    chart = BrowChart(x, y, 0., -1., faces, np.arange(4), np.empty((2,*SHAPE,3)), np.empty((2,*SHAPE,3)),
                      np.ones((2,*SHAPE), dtype=bool), {}, {})
    template = combine_brows({'left': [trace('front', (6, 34))]}, SHAPE)
    fit = SimpleNamespace(vertices=v)
    writes = brow_uv_pixels(chart, template, fit, uv, size)
    for side in SIDES:
        rows = [layer for layer in writes if layer[0] == side]
        assert rows
        columns = np.concatenate([row[-1] for row in rows])
        assert columns.min() >= 6 and columns.max() <= 33
        assert len(np.unique(columns)) >= 24
        np.testing.assert_array_equal(np.rint(np.concatenate([row[4] for row in rows])), np.tile([82, 50, 41], (len(columns), 1)))
        xx = np.concatenate([row[2] for row in rows])
        assert (xx < 64).all() if side == 'left' else (xx > 109).all()


def test_retained_original_decal_is_head_masked_and_combined_beneath_new_paint(tmp_path):
    old = np.full((8, 8, 4), [12, 25, 58, 122], dtype=np.uint8)
    path = tmp_path/'decal.png'
    Image.fromarray(old).save(path)
    target = np.zeros_like(old)
    target[3, 1] = [210, 170, 146, 255]
    target[3, 2] = [108, 11, 31, 105]
    protection = [(np.array([3, 3, 3, 3]), np.array([0, 1, 2, 3]), np.array([1., 1., 1., .5]))]
    assert retain_brow_decal(target, path, protection) == 4
    np.testing.assert_array_equal(target[3, 0], old[3, 0])
    np.testing.assert_array_equal(target[3, 1], [210, 170, 146, 255])
    np.testing.assert_array_equal(target[3, 2], [69, 17, 42, 177])
    assert target[3, 3, 3] == 61
    assert not target[:3].any() and not target[4:].any() and not target[3, 4:].any()


def test_clipped_source_switch_follows_a_continuous_covered_ridge_without_a_gap():
    a, b = trace('front', (5, 23), height=4), trace('right', (23, 37), height=12)
    template = combine_brows({'left': [a], 'right': [b]}, SHAPE)
    alpha = template.alpha[:, 5:37]
    centroid = np.arange(SHAPE[0]) @ alpha / alpha.sum(0)
    assert np.max(np.abs(np.diff(centroid))) < 1.25
    assert (alpha.max(0) >= .255).all()
    assert not template.alpha[:, :5].any() and not template.alpha[:, 37:].any()


def test_raised_taper_from_another_view_cannot_cut_or_dark_spot_the_main_arch():
    front = trace('front', (5, 38), height=6, quality=.50)
    oblique = trace('right', (10, 29), height=13, quality=.80)
    oblique.alpha[:, 22:29] *= np.linspace(1., .045, 7)
    template = combine_brows({'right': [front, oblique]}, SHAPE)
    interior = template.alpha[:, 12:34]
    np.testing.assert_array_less(.76, interior.sum(0))
    centers = np.arange(SHAPE[0]) @ interior / interior.sum(0)
    assert np.abs(np.diff(centers)).max() < 1.25
    assert not template.alpha[:, :5].any() and not template.alpha[:, 38:].any()
    assert template.sources['left']['mirrored_columns'] == 33
    assert template.sources['right']['views'] == ['front', 'right']


def test_explicitly_preserved_brow_neither_supplies_nor_receives_replacement_pixels():
    template = combine_brows({'left': [trace('front', (7, 18))], 'right': [trace('right', (22, 35))]},
                             SHAPE, preserve={'right'})
    assert template.supported_columns['left'][7:18].all()
    assert not template.supported_columns['right'].any()
    assert not template.alpha[:, 18:].any()
    assert template.sources['right'] == {'source': 'preserve', 'views': [], 'measured_columns': {},
                                         'mirrored_columns': 0}


def test_hair_cut_tapers_both_brows_within_the_supported_span_only():
    alpha = np.zeros((18, 130), dtype=float)
    alpha[5:13, 14:102] = .66
    supported = alpha.any(0)
    uncut = alpha.copy()
    assert taper_clipped_tail(uncut, supported, clipped=False) == 0
    np.testing.assert_array_equal(uncut, alpha)
    assert taper_clipped_tail(alpha, supported, clipped=True) == 20
    assert np.all(np.diff(alpha.sum(0)[82:102]) < 0.)
    assert alpha[:, 101].sum() < .08
    assert not alpha[:, 102:].any()
    assert np.all(alpha[5:13, 14:82] == .66)
    assert taper_clipped_tail(alpha, supported, clipped=True) == 0


def test_retention_is_metric_and_never_restores_ink_where_replacement_is_known():
    gap = np.r_[np.ones(28, bool), np.zeros(10, bool), np.ones(3, bool), np.zeros(5, bool), np.ones(30, bool)]
    keep = retention_weights(gap)
    assert not keep[24:46].any()  # sub-mm holes never reintroduce an old stripe
    assert keep[0] == keep[-1] == 1.
    assert np.max(np.abs(np.diff(keep))) < .12
    assert retention_weights(np.ones(8, bool)).all()
    assert not retention_weights(np.zeros(8, bool)).any()


def test_baked_brow_fallback_keeps_only_ink_and_is_independent_of_skin_replacement():
    size = 384
    y, x = np.mgrid[:size, :size]
    skin = np.broadcast_to([188., 149., 121.], (size, size, 3)).astype(np.float32).copy()
    skin += (.027*(x-180)+.013*(y-190))[..., None]
    ink = (x > 111) & (x < 247) & (y >= 180) & (y < 184)
    base = skin.copy()
    base[ink] *= .51
    noise = (x == 170) & (y == 150)
    base[noise] -= 12.  # outside the anatomical brow footprint
    footprint = (x >= 106) & (x <= 256) & (y >= 176) & (y < 189)
    rows, cols = np.nonzero(footprint)
    face = np.ones(ink.shape, dtype=bool)
    face[175:191, 239:] = False
    retained, rebuilt = base.copy(), base.copy()
    values = np.ones(len(cols))
    assert not split_native_brow_ink(base, rebuilt, np.zeros_like(x, dtype=np.float32), face, face,
                                    [(rows, cols, values, np.zeros_like(values))])
    layers = split_native_brow_ink(base, retained, np.zeros_like(x, dtype=np.float32), face, face,
                                 [(rows, cols, values, np.where(cols > 207, .65, 0.))])
    np.testing.assert_array_equal(retained, rebuilt)
    assert layers and (layers[0][1] > 207).all() and (layers[0][1] < 239).all()
    assert (layers[0][2] <= .65).all()
    np.testing.assert_allclose(retained[ink & (x < 231)], skin[ink & (x < 231)], atol=.55)
    np.testing.assert_array_equal(retained[noise | ~face], base[noise | ~face])
    np.testing.assert_allclose(retained[footprint & ~ink & face], skin[footprint & ~ink & face], atol=.55)

def test_only_a_well_supported_paired_arch_can_drop_its_disconnected_old_tip():
    shape = (18, 220)
    alpha = np.zeros(shape, dtype=np.float32)
    alpha[6:13, 24:187] = .65
    supported = alpha.any(0)
    chart = SimpleNamespace(x=.003+SPACING*np.arange(shape[1]), center=0.,
        fitted_ridge={'left': np.array([[-.010, 0, 0], [-.054, 0, 0]]),
                      'right': np.array([[.010, 0, 0], [.055, 0, 0]])})
    template = SimpleNamespace(tapered_tail_columns=20, supported_columns={s: supported.copy() for s in SIDES})
    painted = {s: supported.copy() for s in SIDES}
    painted['left'][186:] = False  # texels need not land on the very last sample
    assert paired_tail_cleanup(chart, template, painted) == 187
    assert not template.supported_columns['left'][187:].any()  # no claimed new photo pigment
    assert paired_tail_cleanup(chart, template, painted, veto={'right'}) is None
    # A tiny UV remnant does not prove the whole brow has been replaced.
    only_tip = {**painted, 'right': np.arange(shape[1]) == 186}
    assert paired_tail_cleanup(chart, template, only_tip) is None
    missing_body = {**painted, 'right': supported & ((np.arange(shape[1]) < 36) | (np.arange(shape[1]) >= 178))}
    assert paired_tail_cleanup(chart, template, missing_body) is None
    # An unobserved internal interval and a long unobserved tail both preserve.
    template.supported_columns['left'][73:92] = False
    template.supported_columns['right'][73:92] = False
    assert paired_tail_cleanup(chart, template, painted) is None
    template.supported_columns = {s: supported.copy() for s in SIDES}
    chart.fitted_ridge['right'][1, 0] = .063
    assert paired_tail_cleanup(chart, template, painted) is None
    chart.fitted_ridge['right'][1, 0] = .055
    template.tapered_tail_columns = 0
    assert paired_tail_cleanup(chart, template, painted) is None


def test_native_ink_is_not_cleared_across_an_unwritten_part_of_the_uv():
    supported = (np.arange(48) >= 4) & (np.arange(48) < 46)
    painted = np.zeros(48, dtype=bool)
    painted[[7, 13, 38, 43]] = True
    written = written_columns(supported, painted)
    assert written[4:17].all() and written[35:46].all()
    assert not written[17:35].any()
    assert not written[~supported].any()
    np.testing.assert_array_equal(written_columns(supported, np.zeros(48, dtype=bool)), np.zeros(48, dtype=bool))


def test_clear_brow_roots_veto_the_false_medial_donor_but_keep_a_real_side_tail():
    front_l = trace('front', (14, 29), height=6)
    front_r = trace('front', (14, 29), height=7)
    collar = np.zeros(SHAPE[1], dtype=bool)
    collar[3:14] = True
    front_l.medial_clear = front_r.medial_clear = collar
    side = trace('right', (5, 38), height=11)
    result = combine_brows({'left': [front_l, side], 'right': [front_r]}, SHAPE)
    assert result.rejected_medial_columns == 9
    assert not result.alpha[:, :14].any()
    assert result.clear_columns['right'][3:14].all()
    assert result.supported_columns['left'][14:38].all()
    np.testing.assert_array_equal(result.supported_columns['left'], result.supported_columns['right'])
    assert result.sources['right']['mirrored_columns'] == 9
    # Only one verified root is not evidence against a genuine side donor.
    front_r.medial_clear = None
    valid = combine_brows({'left': [front_l, side], 'right': [front_r]}, SHAPE)
    assert valid.rejected_medial_columns == 0 and valid.alpha[:, 5:14].any()


@pytest.mark.parametrize('case', ['hard_cut', 'natural_feather', 'measured_front', 'one_root_unclear'])
def test_medial_veto_softens_only_an_oblique_hard_cut(case):
    shape = (35, 205)

    def evidence(view, start, lo, hi, *, collar=False):
        alpha = np.zeros(shape, dtype=np.float32)
        alpha[lo:hi, start:170] = .72
        medial = np.zeros(shape[1], dtype=bool)
        if collar:
            medial[6:25] = True
        return BrowEvidence(view, alpha, np.broadcast_to([82., 50., 41.], (*shape, 3)),
                            np.ones(shape, dtype=bool), np.ones(shape[1]), medial_clear=medial)

    side = evidence('right', 10, 10, 26)
    left = evidence('front', 34, 10, 26, collar=True)
    right = evidence('front', 25 if case == 'measured_front' else 34, 10, 26,
                     collar=case != 'one_root_unclear')
    if case == 'natural_feather':
        side.alpha[:, 25:37] *= np.linspace(.03, 1., 12)
    template = combine_brows({'left': [left, side], 'right': [right]}, shape)
    assert template is not None
    np.testing.assert_array_equal(template.supported_columns['left'], template.supported_columns['right'])
    if case == 'one_root_unclear':
        assert template.rejected_medial_columns == template.feathered_medial_columns == 0
        assert template.alpha[:, 10].max() > .69
        return
    assert not template.alpha[:, :25].any()
    assert not template.alpha[:, 170:].any()
    assert template.rejected_medial_columns == 15
    assert template.alpha[:, 64].max() > .69  # No effect on the arch body/tail.
    if case == 'hard_cut':
        width = template.feathered_medial_columns
        assert 6 <= width <= 14
        cap = template.alpha[:, 25:25+width]
        assert cap.max(0)[0] < .015
        assert np.all(np.diff(cap.sum(0)) > 0.)
        assert np.all(cap[10:26] > 0.) and np.max(cap[:10]) < 1e-6
    else:
        assert template.feathered_medial_columns == 0
        if case == 'measured_front':
            assert template.alpha[:, 25].max() > .69
        else:
            assert template.alpha[:, 25].max() < .03


def test_medial_corridor_stops_at_occlusion_and_requires_the_visible_root():
    a = trace('front', (16, 34))
    rows, cols = np.indices(SHAPE, dtype=float)
    xy = np.stack((.23+cols*.003, .40+rows*.003), -1)
    clear = np.ones(SHAPE, dtype=bool)
    clear[:, 7:9] = False
    root = xy[8, 17]
    known = clear_medial_brow(a.alpha, clear, xy, root, (700, 1000))
    assert known[9:13].all() and not known[:9].any() and not known[13:].any()
    assert clear_medial_brow(a.alpha, clear, xy, xy[8, 4], (700, 1000)) is None
    clear[:, 16:20] = False
    assert clear_medial_brow(a.alpha, clear, xy, root, (700, 1000)) is None


def test_safety_collar_does_not_turn_a_blunt_hair_cut_into_a_measured_tip():
    shape = (44, 205)
    alpha = np.zeros(shape)
    alpha[14:30, 12:180] = .70
    alpha[:, 174:180] *= np.array([.85, .63, .46, .24, .12, .05])
    rgb = np.broadcast_to([75., 48., 43.], (*shape, 3))
    clear = np.ones(shape, dtype=bool)
    clear[:, 180:] = False
    source = BrowEvidence('front', alpha, rgb, clear, np.ones(shape[1]), clipped=True)
    pair = combine_brows({'left': [source]}, shape)
    assert pair.tapered_tail_columns == 20
    assert pair.alpha[:, 168].sum() < .65*alpha[:, 168].sum()
    assert not pair.alpha[:, 180:].any()
    np.testing.assert_array_equal(pair.supported_columns['left'], pair.supported_columns['right'])
    assert pair.sources['right']['source'] == 'mirror'
    assert pair.sources['left']['measured_columns']['front'] > 130
    verified = BrowEvidence('right', alpha, rgb, np.ones_like(clear), np.ones(shape[1]))
    with_donor = combine_brows({'left': [source, verified]}, shape)
    assert with_donor.tapered_tail_columns == 0
    assert with_donor.alpha[:, 168].sum() > pair.alpha[:, 168].sum()



def brow_polygon(x0, x1, y0=.25, y1=.35):
    return [Point(x=x, y=y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


@pytest.mark.parametrize('visibility', ['partial', 'occluded', 'unknown'])
def test_occluding_completion_advice_does_not_disable_brow_symmetry(visibility):
    donor = Cosmetic(kind='brow', side='left', polygon=brow_polygon(.58, .75), color='#463630')
    front = FaceObservation(face_count=1, usable=True, cosmetics=[donor],
                            regions={'right_brow': RegionEvidence(visibility=visibility, completion='preserve')},
                            occlusions=[brow_polygon(.23, .41)])
    analysis = SimpleNamespace(observations={'front': front})
    photos = {'front': SimpleNamespace(image=Image.new('RGB', (300, 440)))}
    views, reserved = collect_brow_observations(analysis, photos, SimpleNamespace(cameras=photos))
    assert [row[1] for row in views['front']] == ['left']
    assert reserved == set()
    m = combine_brows({'left': [trace('front', (6, 30))]}, SHAPE, preserve=reserved)
    assert m.sources['right']['source'] == 'mirror'
    assert m.sources['right']['mirrored_columns'] == 24
    np.testing.assert_array_equal(m.supported_columns['left'], m.supported_columns['right'])


def test_unpainted_brow_override_needs_evidence_across_its_entire_corridor():
    front = FaceObservation(face_count=1, usable=True,
        cosmetics=[Cosmetic(kind='brow', side='left', polygon=brow_polygon(.58, .75), color='#463630')],
        regions={'right_brow': RegionEvidence(visibility='visible')},
        landmarks={'brow_right_inner': Point(x=.40, y=.31), 'brow_right_outer': Point(x=.23, y=.32)})
    analysis = SimpleNamespace(observations={'front': front})
    photos = {'front': SimpleNamespace(image=Image.new('RGB', (300, 440)))}
    fit = SimpleNamespace(cameras=photos)
    assert collect_brow_observations(analysis, photos, fit)[1] == {'right'}
    # A strand splits the arch without covering either annotated endpoint.
    front.occlusions = [brow_polygon(.29, .33, .275, .365)]
    assert collect_brow_observations(analysis, photos, fit)[1] == set()
    front.occlusions = []
    front.landmarks['brow_right_outer'].inferred = True
    assert collect_brow_observations(analysis, photos, fit)[1] == set()


def test_clear_same_side_view_supplies_brow_despite_front_preserve_advice():
    pigment = Cosmetic(kind='brow', side='right', polygon=brow_polygon(.22, .40), color='#473731')
    front = FaceObservation(face_count=1, usable=True,
        cosmetics=[pigment], occlusions=[brow_polygon(.16, .48)],
        regions={'right_brow': RegionEvidence(visibility='occluded', completion='preserve')})
    right = FaceObservation(face_count=1, usable=True, cosmetics=[pigment])
    analysis = SimpleNamespace(observations={'front': front, 'right': right})
    photos = {view: SimpleNamespace(image=Image.new('RGB', (340, 460))) for view in analysis.observations}
    views, reserved = collect_brow_observations(analysis, photos, SimpleNamespace(cameras=photos))
    assert not views['front'] and [row[1] for row in views['right']] == ['right']
    assert not reserved
    m = combine_brows({'right': [trace('right', (7, 36))]}, SHAPE, preserve=reserved)
    assert m.sources['right']['source'] == 'other_view'
    assert m.sources['left']['source'] == 'mirror'


@pytest.mark.parametrize('stop,expected', [(112, True), (163, False)])
def test_native_ink_handoff_is_bilateral_and_only_for_a_long_unseen_tail(stop, expected):
    from autoface.brows import BrowTemplate

    x = np.arange(190)*SPACING+.010
    ridge = {'left': np.array([[-x[8], 0, 0], [-x[172], 0, 0]]),
             'right': np.array([[x[8], 0, 0], [x[172], 0, 0]])}
    chart = SimpleNamespace(x=x, center=0., fitted_ridge=ridge)
    shared = (np.arange(len(x)) >= 9) & (np.arange(len(x)) < stop)
    clear = {side: np.zeros_like(shared) for side in SIDES}
    painted = {side: shared.copy() for side in SIDES}
    support = {side: shared.copy() for side in SIDES}
    template = BrowTemplate(np.zeros((12, len(x))), np.zeros((12, len(x), 3)), {}, int(shared.sum()),
                            support, clear, tapered_tail_columns=20)
    handoff = clipped_tail_handoff(chart, template, painted)
    assert (handoff is not None) == expected
    if handoff is None:
        return
    assert handoff == slice(stop-20, stop)
    unknown = ~shared
    unknown[stop+13:stop+15] = False  # A later clear-skin veto stays clear.
    old = retention_weights(unknown)
    keep = retention_weights(unknown, handoff=handoff)
    assert old[stop-7:stop+5].max() == 0.
    assert keep[stop-7] > .65 and (keep[stop:stop+13] == 1.).all()
    assert (keep[stop+13:stop+15] == 0.).all()
    np.testing.assert_array_equal(keep[:stop-20], old[:stop-20])
    clear['right'][stop+1] = True
    assert clipped_tail_handoff(chart, template, painted) is None
    clear['right'].fill(False)
    painted['right'][stop-38:stop-20] = False
    assert clipped_tail_handoff(chart, template, painted) is None
    painted['right'][:] = shared
    assert clipped_tail_handoff(chart, template, painted, veto={'right'}) is None
    support['right'][30] = False
    assert clipped_tail_handoff(chart, template, painted) is None


@pytest.mark.parametrize('offset', [-5., 0., 7.])
def test_tail_join_moves_the_native_ridge_only_near_the_measured_arch(offset):
    y, x = np.indices((48, 132))
    handoff = slice(60, 80)
    truth = 18.+.12*(x-80)
    photo = .75*np.exp(-.5*((y-truth)/2.)**2)*(x < 80)
    native = .8*np.exp(-.5*((y-truth-offset)/1.8)**2)*(x < 124)
    clear = np.zeros(132, bool)
    clear[110] = True
    shift = tail_join_offsets(photo, native, handoff, clear)
    assert shift is not None
    assert shift[80] == pytest.approx(-offset, abs=.03)
    assert not shift[:61].any() and not shift[110:].any()
    assert max(abs(np.diff(shift))) <= .8


@pytest.mark.parametrize('invalid', ['measured_clear', 'missing_shoulder', 'too_far', 'tiny_fragment'])
def test_tail_join_abstains_without_contiguous_compatible_ink(invalid):
    y, x = np.indices((64, 128))
    handoff = slice(60, 80)
    photo = .80*np.exp(-.5*((y-23)/2.)**2)*(x < 80)
    native = .90*np.exp(-.5*((y-27)/2.)**2)*(x < 122)
    clear = np.zeros(128, bool)
    if invalid == 'measured_clear':
        clear[74] = True
    elif invalid == 'missing_shoulder':
        native[:, 74:78] = 0.
    elif invalid == 'too_far':
        native = .90*np.exp(-.5*((y-45)/2.)**2)*(x < 122)
    else:
        photo[:, :72] = 0.
    assert tail_join_offsets(photo, native, handoff, clear) is None


def test_native_ink_is_premultiplied_and_retains_its_original_layer_order():
    y, x = np.array([5]), np.array([7])
    a = np.array([.5], dtype=np.float32)
    footprints = [(y, x, np.ones(1), np.array([.25]))]
    decal = np.zeros((16, 16, 4), dtype=np.uint8)
    decal[y, x] = [32, 160, 48, 204]
    baked = [(y, x, a, np.array([[80., 40., 24.]]))]
    kept = [(y, x, a*.25, baked[0][3])]
    raw, retained, row, col = native_brow_tile(footprints, baked, kept, decal, 16)
    assert (row, col) == (5, 7)
    np.testing.assert_allclose(raw[0, 0], np.r_[.1*baked[0][3][0]+.8*decal[y, x][0,:3], .9], atol=1e-5)
    np.testing.assert_allclose(retained[0, 0], np.r_[.1*baked[0][3][0]+.2*decal[y, x][0,:3], .3], atol=1e-5)


def test_join_limits_both_atlases_to_face_and_leaves_the_rest_of_the_tail_native():
    from autoface.brows import BrowTemplate

    # Two planar skin quads with independent, mirrored UV chart placements.
    ny, nx, size = 48, 132, 320
    x, y = .006+SPACING*np.arange(nx), SPACING*np.arange(ny)
    u, v = np.meshgrid(x, y)
    signs = (-1, 1)
    vertices = np.array([[s*xx, yy, .1] for s in signs for xx, yy in
                         [(x[0], y[0]), (x[-1], y[0]), (x[-1], y[-1]), (x[0], y[-1])]])
    faces = np.array([[0,1,2], [0,2,3], [4,5,6], [4,6,7]])
    chart = BrowChart(x, y, 0., -1., faces, np.arange(4),
                      np.stack([np.stack((s*u, v, np.full_like(u, .1)), -1) for s in signs]),
                      np.zeros((2, ny, nx, 3)), np.ones((2, ny, nx), bool), {}, {})
    uv = np.array([[start+col, 5+row] for start in [3, 157]
                   for col, row in [(0,0),(nx-1,0),(nx-1,ny-1),(0,ny-1)]], float)
    rows, cols = np.indices((ny, nx))
    photo = .65*np.exp(-.5*((rows-17.)/2.1)**2)*(cols < 80)
    support = np.arange(nx) < 80
    no = {side: np.zeros(nx, bool) for side in SIDES}
    no['right'][110] = True
    tpl = BrowTemplate(photo, np.zeros((ny, nx, 3)), {}, 80, dict.fromkeys(SIDES, support), no, 20)
    handoff = slice(60, 80)
    retention = {side: retention_weights(~support & ~no[side], handoff=handoff) for side in SIDES}
    footprints, baked, retained = {}, {}, {}
    for i, side in enumerate(SIDES):
        rr, cc = rows.ravel()+5, cols.ravel()+[3,157][i]
        a = (.8*np.exp(-.5*((rows-(22.+i*2))/1.8)**2)*(cols < 125)).ravel()
        b = a*retention[side][cols.ravel()]
        rgb = np.broadcast_to([80., 42., 30.], (len(rr), 3))
        footprints[side] = [(rr, cc, np.ones(len(rr)), retention[side][cols.ravel()])]
        baked[side] = [(rr, cc, a, rgb)]
        retained[side] = [(rr, cc, b, rgb)]
    face = np.ones((size, size), bool)
    face[:, 131:155] = False
    fit = SimpleNamespace(vertices=vertices)
    result = align_native_brow_tails(chart, tpl, handoff, fit, uv, size, footprints, baked, retained,
                                    None, retention, face, face)
    assert result is not None
    layers, diagnostic = result
    assert diagnostic['left'] == pytest.approx(1.25, abs=.09)
    assert diagnostic['right'] == pytest.approx(1.75, abs=.13)
    for i, (rr, cc, alpha, _) in enumerate(layers):
        start = [3,157][i]
        assert face[rr, cc].all()
        at_join = cc == start+80
        assert np.average(rr[at_join], weights=alpha[at_join]) == pytest.approx(22., abs=.65)
        far = cc == start+118
        assert np.average(rr[far], weights=alpha[far]) == pytest.approx(27.+2*i, abs=.13)
        if i == 1:
            assert not (cc == start+110).any()
    baked['right'] = []
    assert align_native_brow_tails(chart, tpl, handoff, fit, uv, size, footprints, baked, retained,
                                  None, retention, face, face) is None
