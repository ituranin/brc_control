import numpy as np
from nav_msgs.msg import OccupancyGrid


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