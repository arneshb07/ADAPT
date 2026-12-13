"""SVG station visualization driven by controller state, not dataset labels."""
from html import escape


def conveyor_html(state, decision=None, *, duration=0.7, part=1, total=1):
    if state not in {'READY','TRIGGERED','CAPTURED','INSPECTED','ROUTED','COMPLETE'}:
        raise ValueError('Unknown controller state')
    duration = max(0.15, min(float(duration), 3.0))
    color = {'PASS':'#34d399','REVIEW':'#fbbf24','FAIL':'#f87171'}.get(decision, '#cbd5e1')
    status = {'READY':'INFEED / approaching sensor','TRIGGERED':'SENSOR ON / belt stopped',
              'CAPTURED':'IMAGE CAPTURED / awaiting inference','INSPECTED':'INSPECTION COMPLETE / awaiting routing',
              'ROUTED':'VIRTUAL SORTING','COMPLETE':'BATCH COMPLETE'}[state]
    sensor = '#34d399' if state in {'TRIGGERED','CAPTURED','INSPECTED'} else '#475569'
    camera = '#38bdf8' if state in {'CAPTURED','INSPECTED'} else '#64748b'
    dest = {'PASS':(830,135),'REVIEW':(830,225),'FAIL':(830,315)}.get(decision,(830,225))
    motion = ''
    if state == 'READY':
        motion = f'<animateMotion dur="{duration}s" path="M 60 135 L 350 135" fill="freeze" />'
    elif state in {'TRIGGERED','CAPTURED','INSPECTED'}:
        motion = '<animateMotion dur="0.01s" path="M 350 135 L 350 135" fill="freeze" />'
    elif state == 'ROUTED':
        motion = f'<animateMotion dur="{duration}s" path="M 350 135 L 650 135 L 735 {dest[1]} L {dest[0]} {dest[1]}" fill="freeze" />'
    nut = '' if state == 'COMPLETE' else f'''<g>{motion}<polygon points="-22,-13 0,-26 22,-13 22,13 0,26 -22,13" fill="url(#metal)" stroke="{color}" stroke-width="3"/><circle r="11" fill="#334155" stroke="#cbd5e1" stroke-width="2"/></g>'''
    bins = ''
    for label, y, col in [('PASS',135,'#34d399'),('REVIEW',225,'#fbbf24'),('FAIL',315,'#f87171')]:
        active = state == 'ROUTED' and decision == label
        bins += f'<rect x="780" y="{y-35}" width="180" height="70" rx="10" fill="{col}" fill-opacity="{0.20 if active else 0.05}" stroke="{col}" stroke-width="{3 if active else 1}"/><text x="920" y="{y-4}" text-anchor="middle" fill="{col}" font-size="14" font-weight="bold">{label}</text><text x="920" y="{y+15}" text-anchor="middle" fill="#cbd5e1" font-size="10">{ {"PASS":"ACCEPT", "REVIEW":"HOLD", "FAIL":"RESERVED"}[label] }</text>'
    return f'''<!doctype html><html><head><meta charset="utf-8"><style>body{{margin:0;background:#101722;font-family:Arial,sans-serif}}svg{{display:block;width:100%;height:auto;max-height:380px}} .belt{{animation:roll {duration:.2f}s linear 1 forwards}} @keyframes roll{{to{{stroke-dashoffset:-32}}}}</style></head><body>
<svg viewBox="0 0 1000 370" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Virtual conveyor; {escape(status)}">
<defs><linearGradient id="metal" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#e2e8f0"/><stop offset="1" stop-color="#64748b"/></linearGradient></defs>
<rect x="1" y="1" width="998" height="368" rx="16" fill="#101722" stroke="#334155"/>
<text x="24" y="30" fill="#94a3b8" font-size="13" letter-spacing="2">ADAPT / VIRTUAL INSPECTION CELL</text>
<text x="24" y="56" fill="#f1f5f9" font-size="18" font-weight="bold">{escape(status)}</text>
<text x="975" y="30" text-anchor="end" fill="#94a3b8" font-size="13">PART {int(part)} / {int(total)}</text>
<rect x="35" y="96" width="630" height="78" rx="9" fill="#334155" stroke="#64748b" stroke-width="2"/>
<path class="{'belt' if state in {'READY','ROUTED'} else ''}" d="M48 135 H653" stroke="#64748b" stroke-width="64" stroke-dasharray="3 29"/>
<path d="M45 100 H655 M45 170 H655" stroke="#cbd5e1" stroke-width="3"/>
<rect x="307" y="88" width="86" height="94" rx="8" fill="none" stroke="{sensor}" stroke-width="2" stroke-dasharray="6 4"/>
<rect x="319" y="64" width="62" height="28" rx="5" fill="#1e293b" stroke="{camera}" stroke-width="2"/><circle cx="350" cy="78" r="9" fill="{camera}"/>
<path d="M336 92 L315 160 H385 L364 92Z" fill="{camera}" opacity=".12"/>
<rect x="275" y="77" width="16" height="18" rx="3" fill="{sensor}"/><path d="M283 95 V158" stroke="{sensor}" stroke-width="2" stroke-dasharray="4 4"/>
<path d="M650 135 H780 M650 135 L735 225 H780 M650 135 L735 315 H780" fill="none" stroke="#475569" stroke-width="18" stroke-linejoin="round"/>
{bins}
{nut}
<g fill="#cbd5e1" font-size="14" font-weight="bold" text-anchor="middle"><text x="125" y="205">01 / INFEED</text><text x="350" y="205">02 / SENSOR + CAMERA</text><text x="620" y="205">03 / SORTER</text></g>
<rect x="35" y="239" width="630" height="90" rx="10" fill="#182334" stroke="#334155"/>
<text x="53" y="264" fill="#94a3b8" font-size="12">CONTROLLER OUTPUT</text>
<text x="53" y="293" fill="{color}" font-weight="bold" font-size="21">{escape(decision or 'WAITING')}</text>
<text x="53" y="313" fill="#94a3b8" font-size="12">Virtual motion only • no hardware actuation</text>
</svg></body></html>'''
