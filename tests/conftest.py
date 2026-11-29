from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from autoface.geometry import photo_project, reference_project
from autoface.models import Analysis, LANDMARKS


@pytest.fixture
def scene(tmp_path):
    axis_x = np.linspace(-.09, .09, 9)
    axis_y = np.linspace(-.12, .12, 9)
    vertices = np.array([[x, y, .02*(1-(x/.12)**2)] for y in axis_y for x in axis_x])
    triangles = []
    for y in range(8):
        for x in range(8):
            index = y*9+x
            triangles.extend([[index, index+1, index+9], [index+1, index+10, index+9]])
    delta = []
    for i, (x, y, z) in enumerate(vertices):
        amount = .018*np.exp(-((x/.035)**2+(y/.045)**2))
        delta.append([i, amount*(.4 if x >= 0 else -.4), amount, 0.0])
    camera = {"right": [-1., 0, 0], "up": [0, 1., 0], "forward": [0, 0, -1.],
              "position": [0, 0, .8], "ortho_size": .19, "aspect": 1}
    base = tmp_path / "base.png"
    Image.new("RGB", (64, 64), (185, 150, 130)).save(base)
    theta = np.linspace(0, 2*np.pi, 48, endpoint=False)
    roots = [[.08*np.cos(t)*np.sin(p), .09*np.cos(p), .09*np.sin(t)*np.sin(p)]
             for p in np.linspace(.05, 1.9, 12) for t in theta]
    return {"version": 1, "vertices": vertices.tolist(), "triangles": triangles,
            "uv": [[(x+.09)/.18, (y+.12)/.24] for x,y,z in vertices],
            "face_triangles": list(range(len(triangles))), "base_face_path": str(base),
            "cameras": {"front": camera}, "morphs": [{"id": "nose_shape", "label": "Nose Shape",
            "current": 0., "min": -1., "max": 1., "deltas": delta}],
            "scalp": {"roots": roots, "indices": list(range(len(roots)))},
            "character": "test-female", "uv_set": "Base", "topology": "test:81:81"}


@pytest.fixture
def analysis(scene):
    vertices = np.asarray(scene["vertices"])
    deformed = vertices.copy()
    for index, x, y, z in scene["morphs"][0]["deltas"]:
        deformed[index] += .55*np.array([x, y, z])
    photo_camera = {**scene["cameras"]["front"], "rotation": [0, 0, 0], "scale": 2.9, "tx": .51, "ty": .49}
    reference = reference_project(vertices, scene["cameras"]["front"])
    target = photo_project(deformed, photo_camera)[0]
    indices = [10,12,14,16,19,21,23,25,28,30,32,34,37,39,41,43,46,48,50,52,55,57,59,61]
    names = LANDMARKS[:len(indices)]
    point = lambda p: {"x": float(p[0]), "y": float(p[1]), "confidence": .95, "visible": True}
    raw = {"observations": {"front": {"face_count": 1, "usable": True,
                "landmarks": {name: point(target[i]) for name, i in zip(names, indices)},
                "face_outline": [point([.15,.12]),point([.85,.12]),point([.85,.88]),point([.15,.88])],
                "face_outline_closed": True,
                "cosmetics": [{"kind": "lip", "polygon": [point([.4,.4]),point([.6,.4]),point([.6,.6]),point([.4,.6])],
                               "color": "#993030", "opacity": .7}]}},
           "reference_landmarks": {"front": {name: point(reference[i]) for name, i in zip(names, indices)}},
           "hair": {"style": "straight"}, "skin_color": "#b99682"}
    return Analysis.model_validate(raw)


@pytest.fixture
def fixture_photos(tmp_path):
    path = tmp_path / "photo.png"
    image = Image.new("RGB", (160, 160), (190, 152, 135))
    image.save(path)
    return path
