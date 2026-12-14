import numpy as np

from tools.preview_mesh import render


def test_paint_stays_visible_on_slanted_surface():
    # The small triangle is in front of the large one at every shared point.
    vertices = np.array([[-3,-2,-2],[3,-2,2],[0,3,0],
                         [-.5,-.5,-1/3+.02],[.5,-.5,1/3+.02],[0,.5,.02]])
    faces = np.arange(6).reshape(2,3)
    colors = np.repeat([[0,0,180],[200,0,0]],3,axis=0)
    im = render(vertices,faces,colors,az=90,el=0,size=120,frame_from=[[-3,-3,-3],[3,3,3]],
                perspective_depth=True)
    np.testing.assert_array_equal(im[60,60],[0,0,200])
