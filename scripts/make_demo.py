"""Render 落日球场, an original, silent, hand-labelled animation for ReCut."""
from pathlib import Path
import math
import json
import random
import sys

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples"
TMP = ROOT / "cache" / "temp" / "demo"
OUT.mkdir(exist_ok=True, parents=True)
TMP.mkdir(exist_ok=True, parents=True)
cv.setNumThreads(3)
cv.ocl.setUseOpenCL(False)
W, H, FPS = 1280, 720, 24
AA = cv.LINE_AA
cos, sin, pi = math.cos, math.sin, math.pi
ink = (32, 27, 52)
dark = (55, 37, 62)
gold = (255, 203, 117)
light = (255, 241, 179)
rust = (177, 76, 58)
def P(x,y): return int(round(x)),int(round(y))
def poly(m,pts,c):
    cv.fillPoly(m,[np.array(pts,dtype=np.int32)],c,lineType=AA)
def line(m,a,b,c,w=1):
    cv.line(m,P(*a),P(*b),c,max(1,round(w)),AA)
def cir(m,x,y,r,c):
    cv.circle(m,P(x,y),max(1,int(r)),c,-1,AA)
def box(m,x,y,u,v,c):
    cv.rectangle(m,P(x,y),P(u,v),c,-1,AA)
def ellipse(m,x,y,a,b,c,w=-1,angle=0,u=0,v=360):
    cv.ellipse(m,P(x,y),P(a,b),angle,u,v,c,w,AA)

def court(seed, sx, sy, horizon):
    rnd=random.Random(seed)
    rr=rnd.randint
    y,x=np.indices((H,W),dtype=np.float32)
    h=horizon
    stops=[0,.32,.59,.84,1]
    top=[(77,74,135),(115,73,127),(74,72,121)][seed%3]
    hues=[top,(204,106,135),(248,128,99),(255,171,95),(255,213,139)]
    m=np.dstack([np.interp(y/h,stops,b) for b in zip(*hues)]).astype('uint8')
    # Long brush-like cloud banks with peach-coloured edges.
    for i in range(32):
        cx,cy=rr(-100,W+80),rr(-40,int(h*.86))
        width=rr(50,290); height=rr(9,48)
        a=cy/h
        col=(int(139+103*a),int(79+32*a),int(125-28*a))
        for j in range(4):
            u=cx+rr(-width,width); v=cy+rr(-height,height)
            ww=rr(15,width); hh=max(1,int(height*ww/width*.45))
            ellipse(m,u,v+2,ww+6,hh+2,(255,155+int(a*35),110),angle=-5)
            ellipse(m,u-5,v,ww+3,hh+2,col,angle=-5)
            for k in range(3):
                dx=rr(-ww,ww); r=rr(1,hh+4)
                ellipse(m,u+dx,v-hh-dx*.09,r*3,r,col,angle=-6)
        for j in range(6):
            u=cx+rr(-width,width);v=cy+rr(height,height+50)
            ellipse(m,u,v,rr(6,90),rr(1,2),(255,174,126),angle=-5)
    radius=61 if seed!=6 else 93
    cir(m,sx,sy,radius,(255,251,200))
    for i in range(3):
        hy=h-100+i*34
        pts=[(0,h+50)]
        for j in range(0,W+14,13):
            pts.append((j,hy+30*sin(j*.009+i*2)+23*cos(j*.016+i*3)+rr(-4,4)))
        pts.append((W+20,h+60))
        poly(m,pts,[(227,120,101),(192,92,95),(157,82,98)][i])
    for layer in range(3):
        col=[(169,87,102),(110,64,91),(68,48,77)][layer]
        xx=-30
        while xx<W:
            w=rr(13,52+layer*15); yy=h-rr(29,135)+layer*28
            if abs(xx-sx)<110: yy+=42
            if rr(1,16)==1: yy-=rr(36,95)
            box(m,xx,yy,xx+w,h+30,col)
            edge=xx if xx>sx else xx+w
            line(m,(edge,yy),(edge,h),rust,3)
            box(m,xx+4,yy-rr(1,8),xx+w*.6,yy+1,col)
            if rr(0,3)==0:
                line(m,(xx+10,yy),(xx+10,yy-rr(9,36)),col,2)
            for k in range(yy+6,h,10):
                for q in range(xx+5,xx+w-6,9):
                    if rr(0,5)<2:
                        box(m,q,k,q+rr(2,5),k+3,rnd.choice([gold,(237,131,103),(208,110,98)]))
            xx+=w+rr(0,4)
    # Roofs, distant trees.
    for cluster in range(25):
        u=rr(0,W);v=h-rr(6,48)
        for j in range(50):
            dx=rr(-44,44);dy=rr(0,25)
            cir(m,u+dx,v+dy+dx**2/82,rr(2,12),dark if dy<9 else ink)
    # Atmosphere, bloom and warm scattering over the skyline.
    dist=(x-sx)**2+(y-sy)**2
    glow=np.exp(-dist/147000)
    core=np.exp(-dist/18500)
    m=np.clip(m+glow[:,:,None]*[111,43,4]+core[:,:,None]*[90,75,36],0,255).astype('uint8')
    # Reflective court surface.
    t=np.maximum(0,(y-h)/(H-h))
    floor=np.array([211,108,101])-t[:,:,None]*[163,70,37]
    spec=np.exp(-((x-sx)/(96+225*t))**2)
    floor+=spec[:,:,None]*[100,77,11]
    floor+=np.random.default_rng(seed).standard_normal((H,1,1))*[3,2,2]
    m[h:]=np.clip(floor[h:],0,255).astype('uint8')
    for i in range(120):
        u=rr(-10,W);v=rr(h,H)
        c=m[min(v,H-1),max(0,min(W-1,u))].astype(float)
        line(m,(u,v),(u+rr(5,100),v),tuple(np.clip(c+rr(-10,20),0,255)))
    line(m,(0,h+24),(W,h+24),(254,170,120),3)
    line(m,(165,h),(0,h+145),(230,155,135),5)
    ellipse(m,1010,h+51,530,90,(241,158,133),5,-4)
    ellipse(m,1030,h+42,146,29,(244,160,121),3,-4)
    # Steel fence with a receding diamond mesh.
    fence=m.copy()
    f=h-144
    for i in range(-140,W+160,21):
        line(fence,(i,f),(i-104,h),dark)
        line(fence,(i,f),(i+104,h),dark)
    m=cv.addWeighted(m,.74,fence,.26,0)
    for i in range(14,W,162):
        line(m,(i,f-6),(i,h),ink,6)
        line(m,(i-3,f-4),(i-3,h),(183,95,83),1)
        line(m,(i,h),(i+(i-sx)*.54,h+192),(87,46,73),6)
    for yy in [f,h-33,h-4]:
        line(m,(0,yy),(W,yy),dark,5)
        line(m,(0,yy-3),(W,yy-3),gold)
    # Tall floodlights.
    for u,v in [(62,90),(1193,121)]:
        line(m,(u,v),(u,h),ink,8)
        line(m,(u-4,v),(u-4,h),rust,2)
        line(m,(u,v+69),(u-36,v),ink,4)
        line(m,(u,v+69),(u+36,v),ink,4)
        for k in range(-2,3):
            for j in range(2):
                box(m,u+19*k-9,v+19*j-8,u+19*k+8,v+19*j+8,ink)
                cir(m,u+k*19,v+19*j,6,(217,169,143))
                cir(m,u+k*19,v+19*j,4,light)
    return m

def hoop(m,x,y,s):
    def p(a,b):return P(x+a*s,y+b*s)
    def L(a,b,c=ink,w=3):line(m,p(*a),p(*b),c,w*s)
    def F(a,c):poly(m,[p(*q) for q in a],c)
    L((124,-46),(192,62),ink,21)
    L((120,14),(189,89),ink,14)
    L((190,48),(190,590),ink,23)
    L((179,55),(179,575),rust,3)
    L((196,60),(196,575),(74,44,67),4)
    board=[(-41,-125),(151,-152),(151,17),(-41,26)]
    overlay=m.copy()
    F(board,(75,53,88))
    cv.addWeighted(m,.6,overlay,.4,0,m)
    for edges,w,col in [(board,9,ink),(board,3,(248,170,127)),([(9,-67),(86,-75),(86,-8),(9,-4)],6,light)]:
        for i in range(4):L(edges[i-1],edges[i],col,w)
    L((-39,-125),(-39,29),ink,6)
    L((51,-1),(50,12),ink,9)
    L((50,12),(26,2),ink,7)
    # Knotted tapered net.
    for k in range(12):
        a=k*2*pi/12
        for sign in (-1,1):
            pts=[(r*cos(a+sign*t),v+r*.16*sin(a+sign*t)) for r,t,v in [(45,0,0),(34,.43,24),(26,.99,48),(24,1.48,62)]]
            for j in range(3):
                L(pts[j],pts[j+1],(247,218,185) if k<7 else (216,165,139),1.1)
    ellipse(m,x,y,47*s,8*s,ink,round(6*s))
    ellipse(m,x,y,47*s,8*s,(239,81,47),round(3*s))
    ellipse(m,x,y-2*s,47*s,8*s,gold,round(s),0,50,164)

def ball(m,x,y,r,angle):
    cir(m,x,y,r+2,ink)
    cir(m,x,y,r,(237,102,41))
    def rot(a,b):return P(x+r*(cos(angle)*a-sin(angle)*b),y+r*(sin(angle)*a+cos(angle)*b))
    theta=np.linspace(0,pi,30)
    poly(m,[(x+r*cos(a),y+r*sin(a)) for a in theta]+[(x+r*cos(a),y-.05*r+.45*r*sin(a)) for a in theta[::-1]],(148,54,44))
    for pts in [
        [rot(0,-1),rot(0,1)],
        [rot(cos(a),sin(a)*.13) for a in theta],
        [rot(.58+.64*t*t,t) for t in np.linspace(-.52,.52,20)],
        [rot(-.58-.64*t*t,t) for t in np.linspace(-.52,.52,20)],
    ]:
        cv.polylines(m,[np.array(pts,np.int32)],False,(69,31,42),max(1,round(r*.065)),AA)
    ellipse(m,x,y,r-1,r-1,gold,max(1,round(r*.08)),0,204,306)

def player(m,x,y,s,n,t,jump=False,reach=0):
    def p(a,b):return P(x+a*s,y+b*s)
    def F(arr,c):poly(m,[p(*q) for q in arr],c)
    def L(a,b,c,w=2):line(m,p(*a),p(*b),c,w*s)
    def C(a,b,r,c):cir(m,*p(a,b),r*s,c)
    cloth,shadow,trim=[
        ((37,47,86),(23,26,54),(245,112,61)),
        ((198,57,41),(113,37,51),(255,201,134)),
        ((241,193,139),(155,99,94),(56,45,77))][n]
    skin=(139,69,62);skinlight=(235,118,68)
    # Foreground arms and neck, with warm side lighting.
    F([(-27,39),(-29,74),(-73,94),(57,95),(22,66),(23,33)],skin)
    F([(-26,39),(-28,70),(13,79),(24,48)],(73,40,54))
    L((22,49),(23,67),gold,2)
    for sign in [-1,1]:
        elbow=sign*105,171
        wrist=(sign*125,242)
        if sign==1:
            elbow=105+15*reach,171-48*reach
            wrist=(163+16*reach,165+13*sin(t*pi*6)-105*reach)
        if jump:
            if n==2:
                elbow=(sign*(109+6*sin(t*pi*4)),24)
                wrist=(sign*(133+21*sin(t*pi*4)), -50+10*sin(t*4*pi))
            else:
                elbow=(sign*77+20,10)
                wrist=(sign*30+58+15*t,-79+12*t)
        for width,col in [(40,ink),(36,skin)]:
            L((sign*76,103),elbow,col,width)
            L(elbow,wrist,col,width*.68)
            C(*wrist,14,col)
        L((elbow[0]+11,elbow[1]),(wrist[0]+10,wrist[1]),skinlight,5)
        L((elbow[0]+13,elbow[1]),(wrist[0]+12,wrist[1]),gold,1.6)
        if jump:
            L((elbow[0]-2,elbow[1]+21),(elbow[0]+6,elbow[1]-4),rust,13)
            C(*wrist,13,skin)
            for j in range(4):
                xx=wrist[0]+j*4-7;yy=wrist[1]-6
                dx=(j-1.5)*1.6+(14*t if n==0 else 0)
                L((xx,yy),(xx+dx,yy-20+abs(j-1)*3),skinlight,3.8)
            L((wrist[0]-7*sign,wrist[1]),(wrist[0]-17*sign,wrist[1]-12),skinlight,5)
    # Oversized jersey, piping, embroidered number and folds.
    jersey=[(-80,92),(-39,72),(-18,84),(18,84),(38,73),(80,88),(71,125),(83,155),(66,232),(78,278),(-76,278),(-66,235),(-84,147),(-70,122)]
    F(jersey,cloth)
    F([(-80,92),(-40,73),(-6,102),(-39,142),(-54,221),(-24,180),(-33,233),(29,218),(-5,252),(58,264),(52,278),(-76,278),(-66,235),(-84,147),(-70,122)],shadow)
    for k in (-1,1):
        L((k*79,93),(k*70,122),trim,4)
        L((k*70,122),(k*81,149),trim,4)
        L((k*79,150),(k*65,237),trim,3)
        L((k*73,151),(k*59,224),light,1)
        L((k*76,91),(k*39,75),gold,2)
    ellipse(m,*p(-1,68),40*s,23*s,trim,max(1,round(s*4)),0,12,168)
    ellipse(m,*p(-1,71),40*s,23*s,light,max(1,round(s*1.5)),0,12,168)
    F([(53,108),(18,155),(60,123),(62,104)],shadow)
    F([(61,185),(27,232),(54,209)],shadow)
    F([(-63,253),(-11,231),(-39,250)],cloth)
    F([(-64,90),(-37,76),(-16,101)],cloth)
    letter=light if n!=2 else ink
    def text(center,z,size,width,content,color):
        size=size*s
        width=max(1,round(width*s))
        width_px=cv.getTextSize(content,cv.FONT_HERSHEY_DUPLEX,size,width)[0][0]
        cv.putText(m,content,P(x+center*s-width_px/2,y+z*s),cv.FONT_HERSHEY_DUPLEX,size,color,width,AA)
    text(0,119,.6,1,'S U N S E T',letter)
    number=['7','12','3'][n]
    text(2,204,3.25,8,number,trim)
    text(0,201,3.25,6,number,letter)
    # Face in three-quarter rear view.
    F([(-40,-9),(20,-28),(38,-4),(38,7),(44,18),(39,21),(38,39),(27,52),(9,49),(-25,33)],skinlight)
    F([(-10,16),(30,7),(34,36),(28,51),(-6,44)],skin)
    F([(32,5),(39,7),(44,18),(39,21),(36,39)],gold)
    C(15,18,9,skinlight)
    C(16,19,6,skin)
    # A hand-drawn spiky hair silhouette.
    hair=[(-28,49),(-32,34),(-40,39),(-42,17),(-50,25),(-45,0),(-52,2),(-41,-16),(-48,-15),(-32,-34),(-40,-34),(-15,-42),(-24,-49),(3,-45),(13,-54),(15,-46),(36,-43),(26,-39),(46,-34),(39,-30),(50,-14),(39,-16),(43,-4),(30,-6),(28,13),(23,6),(22,27),(13,6),(7,12),(1,34),(-4,29),(-8,48),(-14,40),(-18,51)]
    F(hair,ink)
    F([(-44,-16),(-19,-34),(6,-40),(21,-37),(12,-32),(40,-29),(28,-28),(42,-15),(18,-23),(20,-15),(-6,-21),(-20,-16),(-13,-25)],(68,46,77))
    for j in [9,11,13,15,17,19,21,23]:L(hair[j],hair[j+1],gold,1.3)
    if n==1:
        F([(-46,-10),(10,-15),(42,-8),(41,-2),(3,-7),(-46,-3)],light)
    if n==2:
        C(-34,-28,23,ink)
        ellipse(m,*p(-34,-28),23*s,23*s,gold,max(1,round(1.5*s)),0,191,260)

def render(k):
    sx,sy,h,bx,by,scale=[(719,315,535,971,222,1.12),(331,316,494,271,230,.95),
        (380,426,566,919,286,1.38),(828,333,558,990,177,.88),
        (313,388,622,745,293,2.24),(959,301,507,273,228,1.1),
        (490,269,522,813,217,1.3),(251,276,567,815,277,1.25),(728,333,570,575,286,1.68)][k]
    bg=court(k,sx,sy,h)
    hoop(bg,bx,by,scale)
    # Slight lens falloff and print grain.
    y,x=np.indices((H,W),dtype=np.float32)
    lum=np.clip(1.04-.18*((x-640)/640)**2-.11*((y-360)/360)**2,.65,1.0)
    vignette=cv.merge([lum,lum,lum])
    grain=np.random.default_rng(100+k).normal(0,2.1,(H,W)).astype(np.int16)
    grain=cv.merge([grain,grain,grain])
    motes=[(int(x),int(y)) for x,y in np.random.default_rng(k).random((32,2))*[W,H]]
    for frame in range(FPS*3):
        m=bg.copy()
        t=frame/(FPS*3)
        flock=random.Random(k+14)
        for i in range(7):
            u=sx-230+flock.randint(-110,98)+t*85;v=sy-180+flock.randint(-48,38)-17*t
            r=flock.randint(6,14)
            y1=v-r*(.54+.48*sin(t*16+i))
            poly(m,[(u-r,y1+1),(u-4,v-3),(u,v),(u+4,v-4),(u+r,y1-2),(u,v+2)],dark)
        if k==0:
            ph=(t*3+.5)%1
            player(m,343+20*t,239+5*sin(t*2*pi),1.92,0,t)
            ball(m,703+18*t,543+395*(ph-.5)**2,69,1.1+t*6)
        if k==1:
            reach=1-cos(min(1,t*1.5)*pi/2)
            player(m,804-24*t,193+5*sin(t*3*pi),2.05,1,t,reach=reach)
            ball(m,1193-14*t+240*max(0,3*t-2),565-222*t*1.5,73,-1+t*4)
        if k==2:
            reach=min(1,max(0,t-.34)*2.1)
            player(m,291+36*t,338+6*cos(t*2*pi),1.5,2,t,reach=reach)
            ball(m,589+36*t+max(0,1-t*3)**2*755+max(0,t*5-4)*235,580-242*reach-152*max(0,1-t*3),58,.22+t*4)
        if k==3:
            player(m,319+45*t,338-67*sin(t*pi),1.7,0,t,True)
            ball(m,423+486*t,134-310*t*(1-t)+12*t,48,1.5+t*4)
        if k==4:
            ball(m,745-634*max(0,1-t/.684)**2,95-210*t+728*t*t,77,-1+t*5)
        if k==5:
            player(m,823,277+15*cos(t*pi*3),1.85,2,t,True)
        if k==6:
            ph=(t*2+.5)%1
            ellipse(m,165+275*t,700,51+40*abs(ph-.5),6,(103,59,76))
            ball(m,165+275*t,394+945*(ph-.5)**2,70,3*t)
        if k==7:
            ball(m,120+685*t,360-708*t*(1-t)-186*t,55,6*t)
        if k==8:
            ball(m,575-160*max(0,1-t/.66)**2,60+519*t*t,52,-5*t)
        if k in (4,8):
            # Net stretches around the ball as it hits and springs back.
            force=math.exp(-((t-.76)/.073)**2)
            if t>.52:
                for path in range(7):
                    for sign in (-1,1):
                        pts=[]
                        for rr,dx,dy in [(45,0,0),(36,.48,23),(26,.85,41),(25,1.44,62)]:
                            a=path*pi/6+sign*dx
                            rr+=force*dy*.23
                            pts.append(P(bx+scale*rr*cos(a),by+scale*(dy*(1+force*.22)+rr*.16*sin(a))))
                        cv.polylines(m,[np.array(pts,np.int32)],False,(255,221,178),2,AA)
                ellipse(m,bx,by,47*scale,8*scale,ink,round(6*scale),0,0,180)
                ellipse(m,bx,by,47*scale,8*scale,(243,88,43),round(3*scale),0,0,180)
        for i,(xx,yy) in enumerate(motes):
            cir(m,(xx+t*24)%W,(yy-t*26)%H,1+(i%2),gold if i%3 else light)
        zoom=1+.035*(t if k%2==0 else 1-t)
        m=cv.warpAffine(m,cv.getRotationMatrix2D((sx,sy),0,zoom),(W,H),flags=cv.INTER_LINEAR)
        m=cv.multiply(m,vignette,dtype=cv.CV_8U)
        m=cv.add(m,grain,dtype=cv.CV_8U)
        if frame==0:
            cv.imwrite(str(TMP/f'shot{k}.jpg'),m[:,:,::-1])
            if k<3:
                x,y,w=[(142,79,360),(612,30,380),(148,222,280)][k]
                cv.imwrite(str(OUT/f'p{k+1}.jpg'),cv.resize(m[y:y+w,x:x+w,::-1],(176,176),interpolation=cv.INTER_AREA))
        yield m

def encode(name,seq):
    encoder=ff.write_frames(str(OUT/(name+'.mp4')),(W,H),fps=FPS,codec='libx264',pix_fmt_out='yuv420p',macro_block_size=1,quality=None,output_params=['-crf','18','-preset','veryfast','-threads','3','-movflags','+faststart'])
    encoder.send(None)
    try:
        for k in seq:
            for m in render(k):encoder.send(m)
            print(name,k,flush=True)
    finally:encoder.close()

if __name__=='__main__':
    if '--test' in sys.argv:
        for k in range(9): next(render(k))
    else:
        encode('main',range(6))
        encode('alt',range(6,9))
    people=[dict(id=f'p{i}',name=f'{n} 号球员',thumb=f'p{i}.jpg') for i,n in enumerate([7,12,3],1)]
    def rows(segments):
        return [dict(start=i*3,end=i*3+3,people=[person] if person else [],event=tag)
                for i,(person,tag) in enumerate(segments)]
    labels=dict(main=rows([('p1','开场'),('p2','传球'),('p3','接应'),('p1','出手'),('','进球'),('p3','庆祝')]),
                alt=rows([('','开场'),('','出手'),('','进球')]),people=people)
    (OUT/'labels.json').write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding='utf8')
