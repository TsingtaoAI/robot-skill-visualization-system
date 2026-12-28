"""Pure presentation of inspection events. No navigation or model imports."""
import re

LABELS = {'trash_can': '垃圾桶', 'trash_can_overflowing': '溢出垃圾桶',
          'person': '人', 'car': '汽车', 'bicycle': '自行车',
          'bicycle_fallen': '倒地自行车', 'ebike': '电动自行车',
          'ebike_fallen': '倒地电动车', 'motorcycle': '摩托车',
          'motorcycle_fallen': '倒地摩托车'}

def clean(value, limit=180):
    if not isinstance(value, str):
        raise ValueError('播报内容必须是文字')
    value = re.sub(r'[\x00-\x1f\x7f]', ' ', value)
    return re.sub(r'\s+', ' ', value).strip()[:limit]

def describe(event):
    kind = event.get('kind')
    name = clean(event.get('name', '目标航点'), 60)
    if kind == 'arrival':
        return '已到达' + name + '。'
    if kind == 'started':
        return '开始巡航。' if event.get('patrol') else '开始前往' + name + '。'
    if kind == 'interrupted':
        return '导航已中断。' + clean(event.get('reason', '请查看控制台'), 90)
    if kind == 'completed':
        return '巡航完成，已到达最后航点' + name + '，位置和朝向检查通过。'
    if kind == 'target_found':
        return '发现目标：' + clean(event.get('target', ''), 60) + '。' + clean(event.get('description', ''), 100)
    if kind == 'inspection':
        analysis = event.get('analysis')
        if not isinstance(analysis, dict):
            raise ValueError('缺少有效的识别结果')
        if event.get('success') is not True or 'VLM error' in str(analysis.get('notes', '')):
            return name + '，视觉分析未成功，无法判断现场情况。'
        parts = []
        for key, label in LABELS.items():
            number = analysis.get(key, 0)
            if isinstance(number, (int, float)) and not isinstance(number, bool) and 0 < number <= 10000:
                parts.append(label + str(int(number)) + '个')
        anomalies = analysis.get('anomalies', [])
        if not isinstance(anomalies, list):
            raise ValueError('异常列表格式不正确')
        for item in anomalies[:2]:
            parts.append(clean(item, 35))
        return name + '。' + ('，'.join(parts) if parts else '本次图像分析未报告异常') + '。'
    raise ValueError('不支持的播报事件')


class NavigationEvents:
    """Read-only snapshot adapter. Reconnect/enable baseline suppresses old events."""
    def __init__(self):
        self.previous = None

    def reset(self):
        self.previous = None

    def update(self, current):
        old, self.previous = self.previous, current
        if old is None:
            return []
        session = (current.get('current') or {}).get('id')
        run = current.get('run_id')
        if not run:
            return []
        key = str(session) + ':' + str(run)
        same = session == (old.get('current') or {}).get('id') and run == old.get('run_id')
        patrol = current.get('patrol') or {}
        events = []
        goal = ((current.get('plan') or {}).get('goal') or
                (current.get('last_stop') or {}).get('goal') or {})
        name = goal.get('name') or patrol.get('current_name') or '目标航点'
        if current.get('motion_enabled') and (not same or not old.get('motion_enabled')):
            events.append(dict(id=key + ':started', kind='started', name=name, patrol=bool(patrol.get('active'))))
        if same and patrol and old.get('patrol'):
            before = old['patrol']
            lap, prev_lap = patrol.get('lap', 1), before.get('lap', 1)
            if lap == prev_lap:
                added = [p for p in patrol.get('completed', []) if p not in before.get('completed', [])]
                for point in added:
                    events.append(dict(id=key + ':' + str(lap) + ':' + point, kind='arrival', waypoint_id=point, name='航点'))
            elif lap == prev_lap + 1:
                for point in before.get('waypoint_ids', []):
                    if point not in before.get('completed', []):
                        events.append(dict(id=key + ':' + str(prev_lap) + ':' + point, kind='arrival', waypoint_id=point, name='航点'))
                for point in patrol.get('completed', []):
                    events.append(dict(id=key + ':' + str(lap) + ':' + point, kind='arrival', waypoint_id=point, name='航点'))
        if current.get('state') == 'arrived' and (not same or old.get('state') != 'arrived'):
            kind = 'completed' if patrol and not patrol.get('active') else 'arrival'
            # Completion already includes the final arrival. Do not say it twice.
            events = [e for e in events if e.get('waypoint_id') != goal.get('id')]
            events.append(dict(id=key + ':done', kind=kind, name=name))
        elif same and current.get('state') in ('stopped', 'error', 'closed') and old.get('motion_enabled'):
            events = [dict(id=key + ':interrupted', kind='interrupted', reason=current.get('message', '请查看控制台'))]
        return events
