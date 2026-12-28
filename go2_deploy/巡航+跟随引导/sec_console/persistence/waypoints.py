"""Pure waypoint validation; no files, network, or mutable repository state."""

import math

from .errors import ApiError, identifier


def prepare_document(body, grid, next_revision):
    """Validate and normalize using the current map-coordinate and route rules.

    Keep the caller's revision check outside this function so its ordering and
    error response stay compatible with the previous Store implementation.
    """
    points = body.get("waypoints")
    route = body.get("route", dict(waypoint_ids=[], loop=False))
    if not isinstance(points, list) or len(points) > 200:
        raise ApiError(422, "invalid_waypoints", "最多保存 200 个航点")

    result = []
    identifiers = set()
    for point in points:
        if not isinstance(point, dict):
            raise ApiError(422, "invalid_waypoint", "航点格式错误")
        point_id = identifier(point.get("id"))
        name = point.get("name")
        values = [point.get(key) for key in ("x", "y", "yaw")]
        if point_id in identifiers:
            raise ApiError(422, "duplicate_waypoint", "航点编号重复")
        identifiers.add(point_id)
        if not isinstance(name, str) or not name.strip() or len(name) > 60:
            raise ApiError(422, "invalid_waypoint_name", "航点名称需为 1–60 个字符")
        if any(isinstance(value, bool) or not isinstance(value, (float, int))
               or not math.isfinite(value) for value in values):
            raise ApiError(422, "invalid_coordinate", "航点坐标与朝向必须是有限数字")

        x, y, yaw = values
        grid_x = math.floor((x - grid["origin"][0]) / grid["resolution"])
        grid_y = math.floor((y - grid["origin"][1]) / grid["resolution"])
        if not 0 <= grid_x < grid["w"] or not 0 <= grid_y < grid["h"]:
            raise ApiError(422, "out_of_map", "航点超出地图范围")
        if not 0 <= grid["data"][grid_y * grid["w"] + grid_x] <= 19:
            raise ApiError(422, "not_free_space", "请把航点放在白色已观测空地区域")
        result.append(dict(id=point_id, name=name.strip(), x=x, y=y,
                           yaw=math.atan2(math.sin(yaw), math.cos(yaw))))

    if (not isinstance(route, dict) or not isinstance(route.get("waypoint_ids"), list)
            or type(route.get("loop")) is not bool):
        raise ApiError(422, "invalid_route", "巡航顺序格式错误")
    order = route["waypoint_ids"]
    if (any(not isinstance(item, str) or item not in identifiers for item in order)
            or len(order) != len(set(order))):
        raise ApiError(422, "invalid_route", "巡航顺序含不存在或重复的航点")
    return dict(revision=next_revision, waypoints=result, route=route)
