import runpy
from pathlib import Path

import numpy as np
from PIL import Image


REVIEW = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/Review-FaceSeam.py'))


def test_render_jumps_use_a_shared_visible_material_edge_not_an_overlying_surface():
    # The separate Face/Neck IDs are welded by coincident rest geometry, as
    # in VaM. A Head sheet in front of them must invalidate the apparent join.
    vertices = np.array([[0.,-.015,0.],[0.,.015,0.],[-.025,0.,0.],
                         [0.,-.015,0.],[.025,0.,0.],[0.,.015,0.],
                         [-.03,-.02,-.002],[.03,-.02,-.002],[0.,.03,-.002]])
    scene = {'vertices': vertices, 'triangles': [[0,1,2],[3,4,5]],
             'material_triangles': {'Face':['0'], 'Neck':['1']}}
    camera = {'position': [0.,0.,-.10], 'right':[1.,0.,0.], 'up':[0.,-1.,0.],
              'forward':[0.,0.,1.], 'ortho_size':.04, 'aspect':1.}
    points, shared = REVIEW['visible_seam_samples'](scene, vertices, camera, (200,200))
    assert shared == 1 and len(points) >= 8
    assert np.all(points[:,0,0] < 99.5) and np.all(points[:,2,0] > 99.5)
    bands, _ = REVIEW['visible_seam_samples'](scene, vertices, camera, (200,200), distances=(2.25,4.5))
    assert bands.shape[1:] == (5,2) and len(bands) >= 8
    assert (np.diff(bands[:,:,0],axis=1)>0.).all()
    image = np.full((200,200,3), [113,100,96], dtype=np.uint8)
    image[:, :100] = [103,100,96]
    np.testing.assert_allclose(REVIEW['color_jumps'](Image.fromarray(image), points), 10.)
    scene['triangles'].append([6,7,8])  # An exported but unlabeled foreground surface.
    hidden, shared = REVIEW['visible_seam_samples'](scene, vertices, camera, (200,200))
    assert shared == 1 and not len(hidden)
    hidden_bands, _ = REVIEW['visible_seam_samples'](scene, vertices, camera, (200,200), distances=(2.25,4.5))
    assert hidden_bands.shape == (0,5,2)


def test_slope_adjusted_estimate_distinguishes_hard_edge_from_illumination_ramp():
    x = np.arange(40, dtype=np.uint8)
    image = np.broadcast_to((50+x)[None,:,None], (20,40,3)).copy()
    points = np.array([[[15.,10.],[17.25,10.],[19.5,10.],[21.75,10.],[24.,10.]]])
    np.testing.assert_allclose(REVIEW['estimated_edge_step'](Image.fromarray(image), points), 0.)
    image[:,20:,0] += 10
    np.testing.assert_allclose(REVIEW['estimated_edge_step'](Image.fromarray(image), points), 10.)
