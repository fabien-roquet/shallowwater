"""Smooth scientific surfaces and hidden-line overlays using a pixel depth buffer.

Coordinates are projected screen pixels with smaller z closer to the camera.
Vertex colours are interpolated within triangles rather than painted per face.
"""
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda fn: fn


@njit(cache=True)
def paint_surface(rgb, depth, points, colors):
    """Rasterize a projected rectangular mesh with smooth vertex colours."""
    height, width = depth.shape
    ny, nx = points.shape[:2]
    for row in range(ny-1):
        for col in range(nx-1):
            for half in range(2):
                if half == 0:
                    ra, ca, rb, cb, rc, cc = row, col, row, col+1, row+1, col+1
                else:
                    ra, ca, rb, cb, rc, cc = row, col, row+1, col+1, row+1, col
                a, b, c = points[ra, ca], points[rb, cb], points[rc, cc]
                denominator = (b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
                if abs(denominator) < 1e-12:
                    continue
                xmin = max(0, int(np.floor(min(a[0], b[0], c[0]))))
                xmax = min(width-1, int(np.ceil(max(a[0], b[0], c[0]))))
                ymin = max(0, int(np.floor(min(a[1], b[1], c[1]))))
                ymax = min(height-1, int(np.ceil(max(a[1], b[1], c[1]))))
                for y in range(ymin, ymax+1):
                    for x in range(xmin, xmax+1):
                        wa = ((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/denominator
                        wb = ((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/denominator
                        wc = 1.-wa-wb
                        if min(wa, wb, wc) < -1e-8:
                            continue
                        z = wa*a[2]+wb*b[2]+wc*c[2]
                        if z < depth[y, x]:
                            depth[y, x] = z
                            for channel in range(3):
                                value = (wa*colors[ra, ca, channel]+wb*colors[rb, cb, channel]
                                         +wc*colors[rc, cc, channel])
                                rgb[y, x, channel] = min(255, max(0, int(value+.5)))


@njit(cache=True)
def paint_lines(rgb, depth, segments, color, radius=1.):
    """Draw line segments, hiding every pixel behind a nearer surface."""
    height, width = depth.shape
    for segment in segments:
        a, b = segment[0], segment[1]
        dx, dy = b[0]-a[0], b[1]-a[1]
        length_squared = dx*dx+dy*dy
        if length_squared < 1e-12:
            continue
        xmin = max(0, int(np.floor(min(a[0], b[0])-radius)))
        xmax = min(width-1, int(np.ceil(max(a[0], b[0])+radius)))
        ymin = max(0, int(np.floor(min(a[1], b[1])-radius)))
        ymax = min(height-1, int(np.ceil(max(a[1], b[1])+radius)))
        for y in range(ymin, ymax+1):
            for x in range(xmin, xmax+1):
                t = max(0., min(1., ((x+.5-a[0])*dx+(y+.5-a[1])*dy)/length_squared))
                distance_squared = (x+.5-a[0]-t*dx)**2+(y+.5-a[1]-t*dy)**2
                z = a[2]+t*(b[2]-a[2])
                if distance_squared <= radius*radius and z <= depth[y, x]+1e-7:
                    rgb[y, x] = color
                    depth[y, x] = z
