from pathlib import Path
import csv
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1]
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
rows=list(csv.DictReader((R/'outputs/v4/diagnostics/complementary_cases.csv').open(encoding='utf-8-sig')))
im=Image.new('RGB',(1000,570),'white');d=ImageDraw.Draw(im)
cats=['breakfast_box','juice_bottle','screw_bag','splicing_connectors']
for j,c in enumerate(cats):
 row=next(x for x in rows if x['category']==c)
 p=R/'data/raw'/c/'test/logical_anomalies'/(row['stem']+'.png')
 a=Image.open(p).convert('RGB');a.thumbnail((480,210))
 x=10+500*(j%2);y=10+280*(j//2)
 im.paste(a,(x,y))
 d.text((x,y+215),c+' / '+row['stem'],fill='#173d4e',font=font)
 d.text((x,y+240),'B1 漏检，C0 检出；V4 '+('检出' if row['V4']=='1' else '漏检'),fill='#173d4e',font=font)
im.save(R/'outputs/v4/diagnostics/complementary_cases.png')

