"""Frozen virtual conveyor during interlocks; no claim of physical stop timing."""
import re
from html import escape
from simulation.conveyor_view import conveyor_html


def safety_html(state, decision=None, *, fault=None, paused=False, **kwargs):
    html = conveyor_html(state, decision, **kwargs)
    if fault or paused:
        # Freeze at the logical event boundary (not a physical position model).
        def freeze(match):
            path = match.group(1)
            pairs = re.findall(r'([\d.]+)\s+([\d.]+)', path)
            x, y = pairs[-1]
            return f'<g transform="translate({x} {y})">'
        html = re.sub(r'<g><animateMotion[^>]*path="([^"]+)"[^>]*/>', freeze, html)
        html = html.replace('class="belt"', 'class=""')
    if fault:
        html = re.sub(r'(<text x="24" y="56"[^>]*>).*?(</text>)',
                      lambda m: m[1] + 'VIRTUAL INTERLOCK ACTIVE' + m[2], html)
        html = re.sub(r'(<text x="53" y="293"[^>]*>).*?(</text>)',
                      lambda m: m[1].replace('fill="#cbd5e1"','fill="#f87171"') + escape(fault) + m[2], html)
        html = html.replace('Virtual motion only • no hardware actuation','Progression inhibited • reset and restart required')
    elif state == 'COMPLETE':
        html = html.replace('>WAITING</text>', '>BATCH COMPLETE</text>')
    return html
