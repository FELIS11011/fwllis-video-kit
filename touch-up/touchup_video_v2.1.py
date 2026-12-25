# touch-up v2.1 (container, input = 1080p crop). Lip mask from pre-makeup frame, faster face tracking.
import cv2, numpy as np, sys, subprocess
cv2.setNumThreads(2)
src,out=sys.argv[1],sys.argv[2]
OW,OH=1920,1080; HW,HH=960,540
dec=subprocess.Popen(['ffmpeg','-v','error','-threads','2','-i',src,'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE,bufsize=OW*OH*3*4)
enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{OW}x{OH}','-r','30','-i','-','-i',src,'-map','0:v','-map','1:a','-c:v','libx264','-preset','medium','-crf','21','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-shortest',out],stdin=subprocess.PIPE)
fc=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
x=np.arange(256,dtype=np.float32)/255
lut=None; face=None; n=0; lipref=None; miss=0
def ell(cx_,cy_,rx,ry,ang=0):
    m=np.zeros((OH,OW),np.float32); cv2.ellipse(m,(int(cx_),int(cy_)),(max(1,int(rx)),max(1,int(ry))),ang,0,360,1,-1); return m
def tint(f,m,color,a):
    c=np.array(color,np.float32)[None,None,:]; k=(m*a)[...,None]; return f*(1-k)+(f*c/255)*k
while True:
    b=dec.stdout.read(OW*OH*3)
    if len(b)<OW*OH*3: break
    im=np.frombuffer(b,np.uint8).reshape(OH,OW,3)
    if lut is None:
        m=im.reshape(-1,3).astype(np.float32).mean(0)/255; g=m.mean(); gain=1+0.85*(g/m-1)
        lut=[(np.clip(np.clip(x*gain[c]*1.35,0,1)**0.82,0,1)*255).astype(np.uint8) for c in range(3)]
    u8=cv2.merge([cv2.LUT(im[...,c].copy(),lut[c]) for c in range(3)])
    if n%3==0:
        d=fc.detectMultiScale(cv2.cvtColor(cv2.resize(u8,(HW,HH)),cv2.COLOR_BGR2GRAY),1.1,5,minSize=(80,80))
        if len(d):
            r=np.array(max(d,key=lambda r:r[2]*r[3]),np.float32)*2
            jump=face is None or np.abs(r[:2]-face[:2]).max()>r[2]*0.2
            face=r if jump else face*0.3+r*0.7; miss=0
        else: miss+=1
    n+=1
    if face is None or miss>2:   # no reliable face: colour only, no face edits
        enc.stdin.write(u8.tobytes()); continue
    fx,fy,fw,fh=face
    hsv=cv2.cvtColor(u8,cv2.COLOR_BGR2HSV)
    dark=(hsv[...,2]<110).astype(np.uint8)*255
    body=cv2.dilate(cv2.morphologyEx(dark,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))),np.ones((5,5),np.uint8))
    st=cv2.dilate(cv2.subtract(dark,body),np.ones((3,3),np.uint8)); st[max(0,int(fy+fh*0.15)):,:]=0
    if st.any(): u8=cv2.inpaint(u8,st,5,cv2.INPAINT_TELEA)
    small=cv2.resize(u8,(HW,HH),interpolation=cv2.INTER_AREA)
    ycc_s=cv2.cvtColor(small,cv2.COLOR_BGR2YCrCb)
    mask=cv2.inRange(ycc_s,(40,135,85),(255,180,135))
    mask=cv2.erode(cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),np.ones((7,7),np.uint8))
    mask[cv2.dilate(cv2.Canny(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),25,70),np.ones((5,5),np.uint8))>0]=0
    fe=np.zeros_like(mask); cv2.ellipse(fe,(int((fx+fw/2)/2),int((fy+fh*0.55)/2)),(int(fw*0.36),int(fh*0.52)),0,0,360,255,-1)
    mask=cv2.GaussianBlur(cv2.bitwise_and(mask,fe),(0,0),2.5)
    sm=cv2.bilateralFilter(small,11,55,7); sm=cv2.bilateralFilter(sm,9,45,6)
    sm=cv2.resize(sm,(OW,OH)).astype(np.float32); mk=cv2.resize(mask,(OW,OH)).astype(np.float32)[...,None]/255
    f=u8.astype(np.float32); fine=f-cv2.GaussianBlur(f,(0,0),1.0); f=f*(1-mk)+(sm+0.1*fine)*mk
    u=np.clip(f,0,255).astype(np.uint8)
    lab=cv2.cvtColor(u,cv2.COLOR_BGR2LAB); lab[...,2]=cv2.subtract(lab[...,2],5); lab[...,1]=cv2.add(lab[...,1],2); u=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    hsv=cv2.cvtColor(u,cv2.COLOR_BGR2HSV).astype(np.float32); v=hsv[...,2]/255
    s=hsv[...,1]*(1+0.2*np.clip((v-0.25)/0.5,0,1))
    orange=cv2.GaussianBlur(((hsv[...,0]>5)&(hsv[...,0]<22)&(v<0.45)).astype(np.float32),(0,0),4)
    hsv[...,1]=np.clip(s*(1-0.4*orange),0,255)
    f=cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2BGR).astype(np.float32)
    # lips: from the pre-makeup frame, biggest blob in a tight mouth zone
    ycc=cv2.cvtColor(np.clip(f,0,255).astype(np.uint8),cv2.COLOR_BGR2YCrCb); cr=ycc[...,1].astype(np.float32)
    ref=np.median(cr[int(fy+fh*0.55):int(fy+fh*0.65),int(fx+fw*0.3):int(fx+fw*0.7)])
    lipref=ref if lipref is None else lipref*0.9+ref*0.1
    lip=((cr>lipref+11).astype(np.float32)*ell(fx+fw/2,fy+fh*0.76,fw*0.15,fh*0.065)).astype(np.uint8)
    lip=cv2.morphologyEx(lip,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    nl,lb,stt,_=cv2.connectedComponentsWithStats(lip)
    lipf=np.zeros((OH,OW),np.float32)
    if nl>1:
        big=1+int(np.argmax(stt[1:,cv2.CC_STAT_AREA]))
        if stt[big,cv2.CC_STAT_AREA]<fw*fh*0.05: lipf=(lb==big).astype(np.float32)
    lipf=cv2.GaussianBlur(lipf,(0,0),3)*(ycc[...,0]>70)
    skin=cv2.resize(cv2.GaussianBlur(cv2.inRange(ycc_s,(40,135,85),(255,180,135)).astype(np.float32)/255,(0,0),2),(OW,OH))
    for sx in (-1,1):
        f=tint(f,cv2.GaussianBlur(ell(fx+fw/2+sx*fw*0.27,fy+fh*0.66,fw*0.13,fh*0.085,sx*-15),(0,0),fw*0.045)*skin,(170,150,255),0.45)
        f=tint(f,cv2.GaussianBlur(ell(fx+fw/2+sx*fw*0.40,fy+fh*0.74,fw*0.07,fh*0.17,sx*20),(0,0),fh*0.085)*skin,(185,195,215),0.5)
    f=tint(f,lipf,(150,90,235),0.55)
    fz=cv2.GaussianBlur(ell(fx+fw/2,fy+fh*0.45,fw*0.42,fh*0.3),(0,0),15)[...,None]
    bl=cv2.GaussianBlur(f,(0,0),1.1); f=f+(f-bl)*(1.4*fz*(1-mk)+0.15)
    enc.stdin.write(np.clip(f,0,255).astype(np.uint8).tobytes())
    if n%150==0: print(n,flush=True)
enc.stdin.close(); enc.wait(); print('DONE',n,flush=True)
