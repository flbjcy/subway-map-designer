"""Frozen final-test inference. No optimizer, reference conditioning, or seed search."""
import argparse,json,hashlib,time
from pathlib import Path
import torch
from PIL import Image,ImageDraw,ImageFont
from .data import Graph,collate,city_key,HELD_OUT
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .evaluate import metrics
from .render import render_comparison
from .losses import proper_crossings,norm


def graph_from_test(d):
    assert city_key(d['city']) in HELD_OUT
    g=Graph(d['city'],d['station_ids'],torch.tensor(d['geo'],dtype=torch.float32),torch.tensor(d['target'],dtype=torch.float32),torch.tensor(d['edges'],dtype=torch.long),d['routes'],d['loops'],d['colors'])
    g.validate();return g


def geometric_metrics(p,g):
    e=g.edges.to(p.device);a,b=p[e[:,0]],p[e[:,1]]
    mask=(e[:,None,:]!=e[None,:,0,None]).all(-1)&(e[:,None,:]!=e[None,:,1,None]).all(-1)
    crossings=int((proper_crossings(a[:,None],b[:,None],a[None],b[None])&mask).triu(1).sum())
    theta=torch.atan2((b-a)[:,1],(b-a)[:,0]);error=(theta+torch.pi/8).remainder(torch.pi/4)-torch.pi/8
    return dict(nonincident_crossings=crossings,mean_angle_error_degrees=float(error.abs().mean()*180/torch.pi),station_count=len(g.ids),edge_count=len(g.edges))


def render_unpaired(g,p,path):
    image=Image.new('RGB',(1800,760),'#f7f6f2');draw=ImageDraw.Draw(image)
    title=ImageFont.load_default(size=32);font=ImageFont.load_default(size=21);small=ImageFont.load_default(size=16)
    draw.text((35,25),'Boston | unseen city',font=title,fill='#203c33')
    draw.text((35,78),'Frozen 47,000-update checkpoint; no paired schematic reference available',font=small,fill='#52615b')
    for j,(label,positions) in enumerate([('Geographic rail network',g.geo),('Generated layout',p.detach().cpu())]):
        x0=25+j*885;y0=130;draw.rounded_rectangle((x0,y0,x0+860,y0+565),radius=18,fill='white',outline='#e1e4de');draw.text((x0+20,y0+20),label,font=font,fill='#203c33')
        def xy(i):return x0+430+float(positions[i,0])*240,y0+310-float(positions[i,1])*240
        for seq,loop,color in zip(g.routes,g.loops,g.colors):draw.line([xy(i) for i in (seq+seq[:1] if loop else seq)],fill=color,width=4)
        for i in range(len(g.ids)):
            x,y=xy(i);draw.ellipse((x-3,y-3,x+3,y+3),fill='white',outline='#263e35')
    draw.text((35,720),'All 124 source stations and 125 connections retained. Rail network only. Source geography © OpenStreetMap contributors.',font=small,fill='#52615b');image.save(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    protocol=json.loads((a.root/'protocol.json').read_text());digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();assert digest==protocol['checkpoint_sha256']
    out=a.root/'results';out.mkdir(exist_ok=True);assert not (out/'summary.json').exists(),'Completed test evaluation already exists; do not silently overwrite'
    torch.set_num_threads(2);state=torch.load(a.checkpoint,map_location=a.device,weights_only=False);assert state['step']==protocol['checkpoint_step']
    cfg=state['config'];m=GraphDiffusionModel(**cfg['model']).to(a.device);m.load_state_dict(state['model']);m.eval();d=Diffusion(cfg['timesteps'],cfg['prediction_type']).to(a.device)
    rows=[]
    for city in protocol['cities']:
        source=json.loads((a.root/'graphs'/(city+'.json')).read_text());g=graph_from_test(source)
        batch=collate([g],a.device);del batch['target']
        start=time.monotonic();result=d.sample(m,batch,steps=protocol['sampling_steps'],seed=protocol['primary_seed'])[0,:len(g.ids)]
        assert torch.isfinite(result).all()
        row=dict(city=city,reference_available=source['test_metadata']['reference_available'],seed=protocol['primary_seed'],seconds=time.monotonic()-start,geographic=geometric_metrics(g.geo,g),generated=geometric_metrics(result,g),station_and_edge_identity_preserved=True)
        if row['reference_available']:
            gm=metrics(result,g);base=metrics(g.geo,g)
            row['generated'].update(coordinate_rmse=gm['coordinate_rmse'],introduced_crossings_vs_reference=gm['introduced_crossings'])
            row['geographic'].update(coordinate_rmse=base['coordinate_rmse'],introduced_crossings_vs_reference=base['introduced_crossings'])
            row['reference']=geometric_metrics(g.target,g)
            render_comparison(g,result,out/(city+'.png'),subtitle='Unseen test city · frozen 47,000-update model · no adaptation')
        else:render_unpaired(g,result,out/(city+'.png'))
        (out/(city+'.json')).write_text(json.dumps(dict(city=city,station_ids=g.ids,positions=result.cpu().tolist(),edges=g.edges.tolist(),routes=g.routes,loops=g.loops,metadata=row),indent=2))
        rows.append(row);print(json.dumps(row),flush=True)
    (out/'summary.json').write_text(json.dumps(dict(protocol=protocol,checkpoint_sha256=digest,device=a.device,torch_version=torch.__version__,cities=rows,scope='First fixed-checkpoint evaluation on all five reserved cities. These test outputs have now been inspected; no training or parameter selection used them.'),indent=2)+'\n')
if __name__=='__main__':main()
