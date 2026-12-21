import numpy as np
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker


def drivable_area_grid(mask, meters_per_pixel, stamp):
    height, width = mask.shape
    grid = OccupancyGrid()
    grid.header.frame_id = 'brc_vehicle'
    grid.header.stamp = stamp
    grid.info.resolution = float(meters_per_pixel)
    grid.info.width = height
    grid.info.height = width
    grid.info.origin.position.y = -width * meters_per_pixel / 2.0
    grid.info.origin.orientation.w = 1.0
    # Image up is forward (+x); image right is vehicle right (-y).
    cells = mask[::-1, ::-1].T.astype(np.int8) * 100
    grid.data = cells.ravel().tolist()
    return grid


def centerline_points_marker(points, stamp):
    marker = Marker()
    marker.header.frame_id = 'brc_vehicle'
    marker.header.stamp = stamp
    marker.ns = 'centerline'
    marker.type = Marker.SPHERE_LIST
    marker.action = Marker.ADD
    marker.pose.orientation.w = 1.0
    marker.scale.x = marker.scale.y = marker.scale.z = 0.3
    marker.color.r = 0.1
    marker.color.g = 0.4
    marker.color.b = 1.0
    marker.color.a = 1.0
    # The controller's metric points are (right, forward).
    marker.points = [
        Point(x=float(forward), y=float(-right), z=0.1)
        for right, forward in points
    ]
    return marker