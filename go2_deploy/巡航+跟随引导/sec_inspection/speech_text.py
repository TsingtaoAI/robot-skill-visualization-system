"""Compact speech derived only from an observation's model output."""
import re

def utterance(name, result, incomplete=False):
    name=re.sub(r'\s+', '', str(name))[:16]
    summary=result.get('speech', '')
    if not isinstance(summary,str):summary=''
    summary=re.sub(r'\s+', '', summary)
    if not summary or len(summary)>42:
        features=[str(x).strip() for x in result.get('features', []) if str(x).strip()]
        features=[x for x in features if len(x)<=12][:3]
        summary=('这里可以看到'+ '、'.join(features)+'。') if features else ''
    if not summary:
        text=str(result.get('description') or '')
        sentences=re.split(r'(?<=[。；！？])',text)
        summary=next((s for s in sentences if s and len(s)<=42), text[:40].rstrip('，、；。')+'。')
    prefix='已到达'+name+'。'
    if incomplete:prefix+='部分方向未拍全。'
    return prefix+summary
