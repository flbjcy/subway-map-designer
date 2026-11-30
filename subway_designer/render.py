from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

def render_comparison(graph, generated, path, subtitle='Diagnostic experiment — not evidence of generalization', show_reference=True):
    panels=[('Geographic input',graph.geo),('Reference layout' if show_reference else 'Geographic input — no paired reference',graph.target if show_reference else graph.geo),('Generated sample',generated.detach().cpu())]
    image=Image.new('RGB',(1800,760),'#f7f6f2');draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=21);small=ImageFont.load_default(size=16);title=ImageFont.load_default(size=32)
    draw.text((35,25),graph.name.replace('_',' ').title(),font=title,fill='#203c33')
    draw.text((35,78),subtitle,font=small,fill='#52615b')
    for panel,(label,p) in enumerate(panels):
        x0=25+panel*590;y0=130
        draw.rounded_rectangle((x0,y0,x0+570,y0+565),radius=18,fill='white',outline='#e1e4de')
        draw.text((x0+20,y0+20),label,font=font,fill='#203c33')
        # Identical fixed frame for all panels; no per-panel enlargement of poor samples.
        def xy(i):return (x0+285+float(p[i,0])*215,y0+310-float(p[i,1])*215)
        for route,loop,color in zip(graph.routes,graph.loops,graph.colors):
            seq=route+route[:1] if loop and route[0]!=route[-1] else route
            draw.line([xy(i) for i in seq],fill=color,width=4)
        for i in range(len(p)):
            x,y=xy(i);r=3 if len(p)>60 else 6
            draw.ellipse((x-r,y-r,x+r,y+r),fill='white',outline='#263e35',width=1)
    draw.text((35,720),'Original station identities and connections retained. Straight interstation segments; labels and line-bundle ordering not yet rendered.',font=small,fill='#52615b')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);image.save(path)
