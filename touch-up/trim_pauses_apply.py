import json,sys,subprocess
src,kj,out=sys.argv[1],sys.argv[2],sys.argv[3]
k=json.load(open(kj)); fc=''; 
for i,(a,b) in enumerate(k):
    fc+=f'[0:v]trim={a}:{b},setpts=PTS-STARTPTS[v{i}];[0:a]atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d=0.03,afade=t=out:st={max(0,b-a-0.03)}:d=0.03[a{i}];'
fc+=''.join(f'[v{i}][a{i}]' for i in range(len(k)))+f'concat=n={len(k)}:v=1:a=1[v][a]'
subprocess.check_call(['ffmpeg','-v','error','-y','-i',src,'-filter_complex',fc,'-map','[v]','-map','[a]','-c:v','libx264','-preset','medium','-crf','21','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k',out])
