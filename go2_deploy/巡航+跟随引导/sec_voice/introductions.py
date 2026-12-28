"""Map/revision-scoped introduction selection for the existing arrival observer."""
import re


def validate(plan):
    if not isinstance(plan, dict) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', str(plan.get('map_id', ''))):
        raise ValueError('介绍地图无效')
    if type(plan.get('revision')) is not int or plan['revision'] < 0:
        raise ValueError('介绍航点版本无效')
    points = plan.get('stops')
    if not isinstance(points, list) or not 1 <= len(points) <= 20:
        raise ValueError('介绍航点数量无效')
    result = {}
    for p in points:
        wid, text = p.get('waypoint_id'), p.get('introduction', '')
        if not isinstance(wid, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', wid) or wid in result:
            raise ValueError('介绍航点编号无效')
        if not isinstance(text, str) or len(text) > 180:
            raise ValueError('介绍内容限 180 字')
        result[wid] = text.strip()
    return dict(map_id=plan['map_id'], revision=plan['revision'], texts=result)


def select(config, event, nav, waypoint_doc, meta):
    if not config or event.get('kind') not in ('arrival', 'completed'):
        return None
    mid = nav.get('map_id') or (nav.get('current') or {}).get('map_id')
    if (mid != config['map_id'] or waypoint_doc.get('revision') != config['revision']
            or meta.get('waypoints_require_revalidation')):
        return None
    # Transit completions carry their own ID; terminal arrival derives the accepted goal.
    goal = ((nav.get('plan') or {}).get('goal') or (nav.get('last_stop') or {}).get('goal') or {})
    wid = event.get('waypoint_id') or goal.get('id')
    if wid not in {p.get('id') for p in waypoint_doc.get('waypoints', [])}:
        return None
    return config['texts'].get(wid) or None
