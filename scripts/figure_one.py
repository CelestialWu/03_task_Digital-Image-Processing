import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from pathlib import Path
f=plt.figure(figsize=(12,5.676))
a=f.add_axes([0,0,1,1]); a.set(xlim=(0,1200),ylim=(568,0));a.axis('off')
def box(x,y,w,h,c='white',e='#52606a',dash=False):
 a.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor=e,lw=.95,ls=(0,(6,4)) if dash else '-'))
def t(x,y,s,b=False,z=17):
 a.text(x,y,s,ha='center',va='center',color='#17242b',fontproperties=FontProperties(fname='C:/Windows/Fonts/'+('simhei.ttf' if b else 'simsun.ttc'),size=z),linespacing=1.35)
def arrow(x,y,X,Y):
 a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.35,color='#40545c',shrinkA=0,shrinkB=0,mutation_scale=13))
for i,(x,w,s,c) in enumerate([(5,177,'图像输入','#eef0f1'),(222,240,'图像预处理','#f5f3df'),(502,360,'特征提取与比较','#e7f1e3'),(902,293,'异常评分','#e1eff6')]):
 box(x,5,w,58,c);t(x+w/2,34,s,True,19)
 if i<3:arrow(x+w+4,34,x+w+36,34)
box(5,82,177,480,'#f6f7f8','#78838a',True)
for y,s in [(143,'指定产品类别'),(318,'读取待测图像'),(493,'加载同类\n正常参考库')]:
 box(15,y-45,157,90);t(93,y,s,False,16)
arrow(93,188,93,273);arrow(93,363,93,448)
for j,(title,bg,e) in enumerate([('视觉特征法（B1，最终方案）','#eef6eb','#708d60'),('元件分析法（C0、C1、C2，探索方案）','#ebf5fa','#53829b')]):
 y=82+j*250;m=y+138
 box(222,y,973,230,bg,e,True);t(708,y+29,title,True,18)
 for x,w in [(236,212),(916,265)]:box(x,m-74,w,148,'white',e)
 arrow(182,m,236,m)
 if not j:
  t(342,m,'原图缩放至\n448 × 224\n提取图块特征')
  for k,s in enumerate(['局部：图块最近邻距离','全局：视觉簇占比偏差']):
   v=m-41+82*k;box(502,v-33,360,66,'white',e);t(682,v,s)
   a.plot([448,475,475],[m,m,v],color='#40545c',lw=1.35);arrow(475,v,502,v);arrow(862,v,916,v)
  t(1048,m,'两项分数分别标定\n等权求平均\n得到 B1 异常分数')
 else:
  t(342,m,'提取前景\n对齐产品姿态\n生成元件组成图')
  box(502,m-74,360,148,'white',e)
  for k,s in enumerate(['C0　统计元件组成','C1　加入几何与分区信息','C2　再加入元件间关系']):
   t(542,m-46+k*46,s[:2],True);t(711,m-46+k*46,s[3:])
  arrow(448,m,502,m);arrow(862,m,916,m)
  t(1048,m,'分别检索正常近邻\n依次得到三组\n异常分数')
p=Path('outputs/v2/figures/fig_architecture')
for ext in ['svg','png']:f.savefig(p.with_suffix('.'+ext),dpi=240)
f.savefig('work/report_style/flow_preview.png',dpi=95)

