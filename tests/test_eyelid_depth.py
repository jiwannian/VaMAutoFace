import numpy as np
import pytest

from autoface.eyelids import eyelid_surface_clearance
from autoface.geometry import Fit, project_eye_width_step


@pytest.fixture
def ocular_patch():
    # Sclera projects wholly inside one Face triangle. Checking only its
    # vertices cannot see the sclera even when it crosses the triangle centre.
    vertices = np.array([[.018, .037, .032], [.058, .037, .032], [.038, .078, .032],
                         [.027, .045, .029], [.049, .045, .029], [.038, .068, .029],
                         [.038, .053, .014]])
    triangles = np.array([[0, 1, 2], [3, 4, 5], [4, 3, 6], [5, 4, 6], [3, 5, 6]])
    scene = {'vertices':vertices.tolist(), 'triangles':triangles.tolist(),
             'material_triangles':{'Face':[0], 'sclera':[1,2,3,4]}}
    return scene, vertices, triangles


def test_triangle_depth_finds_breakthrough_between_skin_vertices(ocular_patch):
    scene, vertices, triangles = ocular_patch
    guard = eyelid_surface_clearance(scene, vertices, triangles)
    assert guard is not None
    baseline = guard.measure(vertices)
    assert baseline['exposed_samples'] == 0 < baseline['views']['+1/front']['compared_samples']
    move = np.zeros_like(vertices)
    move[:3, 2] = -.004
    bad = guard.measure(vertices+move)
    assert bad['views']['+1/front']['exposed_samples'] and bad['peak_exposure_mm'] >= 1.-1e-10
    repair = guard.linear_repair(vertices+move, np.array([move]))
    assert repair is not None and repair([0.]).max() > .4
    assert repair([-1.]).max() < .02
    assert guard.measure(vertices+[.003,-.002,.004])['exposed_samples'] == 0


def test_native_readback_rejects_triangle_breakthrough_and_missing_support(ocular_patch):
    scene, vertices, triangles = ocular_patch
    fit = Fit(vertices, np.empty(0), [], {}, 0., 0, {'eyelid_surface_clearance': {}})
    assert not eyelid_surface_clearance({'material_triangles':{'Face':[0]}}, vertices, triangles)
    fit.use_native_vertices(vertices, None, scene=scene)
    assert fit.diagnostics['eyelid_surface_clearance']['exposed_samples'] == 0
    bad = vertices.copy(); bad[:3, 2] -= .004
    with pytest.raises(ValueError, match='眼白穿出'):
        fit.use_native_vertices(bad, None, scene=scene)
    with pytest.raises(ValueError, match='无法验证'):
        fit.use_native_vertices(vertices, None, scene={**scene, 'material_triangles': {}})


def test_width_constraint_preserves_available_margin_and_aperture_direction():
    # Two controls: the first opens a lid but stretches the other eye; the
    # second counteracts the width while contributing little to the aperture.
    step = np.array([.8, 0.]); bounds = (np.array([-1., -.75]), np.array([1., .6]))
    start = np.array([.094, -.055]); delta = np.array([[.075, -.1],[-.032,.060]])
    limit = np.array([.096, .084])
    repaired = project_eye_width_step(step, bounds, start, delta, limit)
    assert np.all(np.abs(start+delta@repaired) <= limit+1e-9)
    assert repaired[0] > .25 and repaired[1] > .20
    np.testing.assert_allclose(project_eye_width_step(repaired,bounds,start,delta,limit), repaired)
