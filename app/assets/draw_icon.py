import numpy as np, math, random, sys
from PIL import Image, ImageFilter, ImageDraw
S=2048
yy,xx=np.mgrid[0:S,0:S].astype(np.float32)
def hexf(h): h=h.lstrip('#'); return np.array([int(h[i:i+2],16)/255 for i in (0,2,4)],np.float32)
def comp(dst,col,a):  # dst HxWx4 premult-free over: col (H,W,3)|(3,), a (H,W)
    a=a[...,None]; c=col if np.ndim(col)==3 else col[None,None,:]
    out_a=a+dst[...,3:]*(1-a)
    dst[...,:3]=(c*a+dst[...,:3]*dst[...,3:]*(1-a))/np.maximum(out_a,1e-6); dst[...,3:]=out_a
def blur(a,r):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.asarray(a,np.float32),r)
def squircle(cx,cy,hw,hh,n=5.0):
    d=(np.abs(xx-cx)/hw)**n+(np.abs(yy-cy)/hh)**n
    return np.clip((1-d)*min(hw,hh)/n*1.0,0,1)  # ~1px AA
def rrect(x0,y0,x1,y1,r):
    cx,cy=(x0+x1)/2,(y0+y1)/2; hw,hh=(x1-x0)/2,(y1-y0)/2
    qx=np.abs(xx-cx)-(hw-r); qy=np.abs(yy-cy)-(hh-r)
    d=np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)-r
    return d  # signed distance
def fill(d): return np.clip(0.5-d,0,1)
def ring(d,w): return np.clip(0.5-(np.abs(d+w/2)-w/2),0,1)
def lin(c0,c1,x0,y0,x1,y1):
    t=((xx-x0)*(x1-x0)+(yy-y0)*(y1-y0))/((x1-x0)**2+(y1-y0)**2); t=np.clip(t,0,1)[...,None]
    return hexf(c0)*(1-t)+hexf(c1)*t
def star(img,cx,cy,core,spike,col='#ffe6b0',glowcol='#f2b54a',g=1.0):
    r=np.hypot(xx-cx,yy-cy)
    comp(img,hexf(glowcol),np.exp(-(r/(core*5))**2)*0.55*g)
    for ang in (0,90):
        a=math.radians(ang); ux,uy=math.cos(a),math.sin(a)
        along=(xx-cx)*ux+(yy-cy)*uy; across=-(xx-cx)*uy+(yy-cy)*ux
        w=core*0.22*np.clip(1-np.abs(along)/spike,0,1)**1.6+0.5
        comp(img,hexf(col),np.clip(w-np.abs(across),0,1)*np.clip(1-np.abs(along)/spike,0,1)**0.7)
    for ang in (45,135):
        a=math.radians(ang); ux,uy=math.cos(a),math.sin(a)
        along=(xx-cx)*ux+(yy-cy)*uy; across=-(xx-cx)*uy+(yy-cy)*ux
        w=core*0.1*np.clip(1-np.abs(along)/(spike*0.45),0,1)+0.3
        comp(img,hexf(col),0.6*np.clip(w-np.abs(across),0,1)*np.clip(1-np.abs(along)/(spike*0.45),0,1))
    comp(img,hexf('#ffffff'),np.clip(core-r,0,1))
    comp(img,hexf(col),np.exp(-(r/(core*1.6))**2)*0.8)
def nebula(img,mask,cx,cy,rad,seed,cols,alpha=0.55):
    rng=np.random.default_rng(seed)
    for c in cols:
        acc=np.zeros((S,S),np.float32)
        for _ in range(14):
            a=rng.uniform(0,2*np.pi); d=rng.uniform(0,rad*0.8); r=rng.uniform(rad*0.15,rad*0.45)
            px,py=cx+d*np.cos(a),cy+d*np.sin(a)
            acc+=np.exp(-((xx-px)**2+(yy-py)**2)/(2*r*r))*rng.uniform(0.3,1)
        acc=acc/acc.max()
        comp(img,hexf(c),acc**1.5*alpha*mask)
def starfield(img,mask,n,seed,rmin,rmax):
    rng=np.random.default_rng(seed)
    for _ in range(n):
        x,y=rng.uniform(0,S,2); r=rng.uniform(rmin,rmax)
        if mask[int(y),int(x)]<0.5: continue
        rr=np.hypot(xx[int(y-20):int(y+20),int(x-20):int(x+20)]-x,yy[int(y-20):int(y+20),int(x-20):int(x+20)]-y) if False else None
        sl=(slice(max(int(y-r-3),0),int(y+r+3)),slice(max(int(x-r-3),0),int(x+r+3)))
        rr=np.hypot(xx[sl]-x,yy[sl]-y); sub=img[sl]
        a=np.clip(r-rr,0,1)*rng.uniform(0.5,1)*mask[sl]
        comp(sub,hexf('#e8eeff'),a); img[sl]=sub
def save(img,name):
    a=(np.clip(img,0,1)*255).astype(np.uint8); Image.fromarray(a,'RGBA').save(name)

def design_A():
    """glass stack: gradient squircle, three frosted cards, nebula + star on the front card"""
    img=np.zeros((S,S,4),np.float32)
    bg=squircle(1024,1024,940,940)
    comp(img,lin('#26346b','#070a17',600,120,1450,1950),bg)
    nebula(img,bg,1350,620,700,1,['#3a5fb0','#6a3c9a'],0.35)
    cards=[(700,430,1760,1270),(520,620,1580,1460),(330,820,1390,1660)]
    for i,(x0,y0,x1,y1) in enumerate(cards):
        d=rrect(x0,y0,x1,y1,110)
        sh=blur(fill(rrect(x0+20,y0+60,x1+20,y1+60,110)),45)
        comp(img,hexf('#000000'),sh*0.55*bg)
        if i<2:
            comp(img,lin('#ffffff','#9fc4ff',x0,y0,x1,y1),fill(d)*(0.10+0.06*i))
            comp(img,lin('#cfe3ff','#5d86c8',x0,y0,x1,y1),ring(d,10)*(0.55+0.2*i))
        else:
            inner=fill(d)
            comp(img,lin('#14204a','#0a1028',x0,y0,x1,y1),inner)
            nebula(img,inner,860,1240,420,7,['#e0566e','#f08a5d','#7a3c8f'],0.6)
            starfield(img,inner,260,3,3,8)
            star(img,860,1240,26,330)
            comp(img,lin('#ffffff','#7ab6ea',x0,y0,x1,y1),ring(d,12)*0.9)
            hl=fill(rrect(x0+12,y0+12,x1-12,y0+200,98))*np.clip((y0+200-yy)/200,0,1)
            comp(img,hexf('#ffffff'),hl*0.08)
    return img

def design_C():
    """layers: three isometric plates (sky -> violet -> amber), star on top"""
    img=np.zeros((S,S,4),np.float32)
    bg=squircle(1024,1024,940,940)
    comp(img,lin('#1d2550','#05070f',400,100,1600,1950),bg)
    nebula(img,bg,1024,900,800,4,['#2f4f9a','#5b2f86'],0.30)
    def plate(cy,h,c0,c1,a=1.0):
        # rhombus centred at (1024,cy): half width 720, half height 400; extruded by h
        pts=lambda dy:[(1024,cy-400+dy),(1744,cy+dy),(1024,cy+400+dy),(304,cy+dy)]
        def poly_mask(p):
            m=Image.new('L',(S,S),0); ImageDraw.Draw(m).polygon(p,fill=255); return np.asarray(m,np.float32)/255
        side=poly_mask([(304,cy),(1024,cy+400),(1744,cy),(1744,cy+h),(1024,cy+400+h),(304,cy+h)])
        top=poly_mask(pts(0))
        sh=blur(poly_mask(pts(h+60)),50)
        comp(img,hexf('#000000'),sh*0.5*bg)
        comp(img,lin(c1,c0,304,cy,1744,cy)*0.55,side*a)
        comp(img,lin(c0,c1,304,cy-400,1744,cy+400),top*a)
        edge=np.clip(blur(top,2)*4*(1-top)*1.5,0,1)
        comp(img,hexf('#ffffff'),edge*0.35*a)
        return top
    plate(1400,70,'#3d5fa8','#5a3f9e',1.0)
    plate(1150,70,'#4c86d6','#7a5fd0',1.0)
    top=plate(900,70,'#0e1a3c','#1c2560',1.0)
    nebula(img,top,1024,900,380,9,['#e0566e','#f08a5d'],0.55)
    starfield(img,top,180,5,3,7)
    m=Image.new('L',(S,S),0); ImageDraw.Draw(m).polygon([(1024,500),(1744,900),(1024,1300),(304,900)],outline=255,width=12)
    comp(img,lin('#cfe6ff','#7ab6ea',304,500,1744,1300),np.asarray(m,np.float32)/255*0.9)
    star(img,1024,880,26,320)
    return img

def design_B():
    """lens: gradient squircle, round aperture with nebula, three stacked arcs on its rim"""
    img=np.zeros((S,S,4),np.float32)
    bg=squircle(1024,1024,940,940)
    comp(img,lin('#202c5e','#06080f',300,100,1700,1950),bg)
    r=np.hypot(xx-1024,yy-1024)
    for k,(rad,c,al) in enumerate([(760,'#2c3e78',0.6),(690,'#3f6bb8',0.8),(620,'#7ab6ea',1.0)]):
        comp(img,hexf(c),np.clip(0.5-np.abs(r-rad)+22,0,1)*al*bg)
    disk=np.clip(560-r,0,1)
    comp(img,lin('#141c40','#070a18',600,500,1450,1550),disk)
    nebula(img,disk,1000,1040,520,11,['#e0566e','#f08a5d','#7a3c8f','#3a7fc0'],0.55)
    starfield(img,disk,300,2,3,8)
    hl=np.clip(560-r,0,1)*np.clip((700-yy)/500,0,1)
    comp(img,hexf('#ffffff'),hl*0.10)
    star(img,1024,1000,28,360)
    return img

def design_As():
    """A for 16-32 px: two cards, larger front card, thick outlines, no specks"""
    img=np.zeros((S,S,4),np.float32)
    bg=squircle(1024,1024,1000,1000)
    comp(img,lin('#26346b','#070a17',600,120,1450,1950),bg)
    for i,(x0,y0,x1,y1) in enumerate([(640,300,1860,1300),(190,640,1500,1760)]):
        d=rrect(x0,y0,x1,y1,150)
        sh=blur(fill(rrect(x0+30,y0+80,x1+30,y1+80,150)),50)
        comp(img,hexf('#000000'),sh*0.55*bg)
        if i==0:
            comp(img,lin('#ffffff','#9fc4ff',x0,y0,x1,y1),fill(d)*0.16)
            comp(img,lin('#cfe3ff','#7a9fd8',x0,y0,x1,y1),ring(d,40)*0.85)
        else:
            inner=fill(d)
            comp(img,lin('#14204a','#0a1028',x0,y0,x1,y1),inner)
            nebula(img,inner,845,1200,520,7,['#e0566e','#f08a5d','#7a3c8f'],0.7)
            star(img,845,1200,70,470,g=1.3)
            comp(img,lin('#ffffff','#7ab6ea',x0,y0,x1,y1),ring(d,48))
    return img

name=sys.argv[1]
img={'A':design_A,'B':design_B,'C':design_C,'As':design_As}[name]()
save(img,f'icon_{name}.png')
