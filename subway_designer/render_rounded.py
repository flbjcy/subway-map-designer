"""SVG stores exact arcs; PNG is a sampled preview of those same paths."""
import html
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

def render_rounded(data,path,subtitle='Learned layout with exact straight segments and tangent circular arcs'):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    im=Image.new('RGB',(1500,1100),'#f7f6f2');draw=ImageDraw.Draw(im);font=lambda n:ImageFont.load_default(size=n)
    draw.text((35,22),data['city'].replace('_',' ').title(),font=font(34),fill='#203c33')
    draw.text((35,76),subtitle,font=font(18),fill='#52615b')
    draw.rounded_rectangle((25,120,1475,1015),radius=20,fill='white',outline='#d9dfd7')
    allp=[p for r in data['paths'] for p in r['points']];lo=[min(p[k] for p in allp) for k in (0,1)];hi=[max(p[k] for p in allp) for k in (0,1)]
    scale=min(1350/max(.1,hi[0]-lo[0]),800/max(.1,hi[1]-lo[1]));cx,cy=[(a+b)/2 for a,b in zip(lo,hi)]
    def xy(p):return (750+(p[0]-cx)*scale,565-(p[1]-cy)*scale)
    lookup={tuple(sorted(r['edge'])):r for r in data['paths']}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1500 1100">','<rect width="1500" height="1100" fill="white"/>',f'<text x="35" y="55" font-family="sans-serif" font-size="32">{html.escape(data["city"])}</text>']
    for route,loop,color in zip(data['routes'],data['loops'],data['colors']):
        seq=route+route[:1] if loop and route[-1]!=route[0] else route
        for a,b in zip(seq,seq[1:]):
            r=lookup[tuple(sorted((a,b)))];draw.line([xy(p) for p in r['points']],fill=color,width=4,joint='curve')
            start,end=xy(r['start']),xy(r['end']);cmd=f'M {start[0]:.6f} {start[1]:.6f}'
            if r['rounded']:
                u,v=xy(r['arc_start']),xy(r['arc_end']);radius=r['radius']*scale;sweep=0 if r['sweep_angle']>0 else 1
                cmd+=f' L {u[0]:.6f} {u[1]:.6f} A {radius:.6f} {radius:.6f} 0 0 {sweep} {v[0]:.6f} {v[1]:.6f}'
            cmd+=f' L {end[0]:.6f} {end[1]:.6f}'
            svg.append(f'<path d="{cmd}" fill="none" stroke="{html.escape(color)}" stroke-width="4"/>')
    radius=3 if len(data['positions'])>150 else 4
    for i,p in enumerate(data['positions']):
        x,y=xy(p);draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill='white',outline='#203c33')
        svg.append(f'<circle cx="{x:.6f}" cy="{y:.6f}" r="{radius}" fill="white" stroke="#203c33"><title>{html.escape(data["station_ids"][i])}</title></circle>')
    draw.text((35,1040),'Every input station and connection retained. Interstation corners rounded; junctions may remain sharp.',font=font(17),fill='#52615b')
    svg.append('</svg>');path.with_suffix('.svg').write_text('\n'.join(svg));im.save(path.with_suffix('.png'))
