# cut silences > 0.6 s (keep 0.15 s padding), output segment list
import subprocess,re,sys,json
f=sys.argv[1]
d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',f]).decode())
o=subprocess.run(['ffmpeg','-i',f,'-vn','-af','silencedetect=noise=-35dB:d=0.6','-f','null','-'],capture_output=True,text=True).stderr
st=[float(x) for x in re.findall(r'silence_start: ([\d.]+)',o)]; en=[float(x) for x in re.findall(r'silence_end: ([\d.]+)',o)]
sil=list(zip(st,en+[d]*(len(st)-len(en))))
keep=[];t=0
for a,b in sil:
    if a-t>0.05: keep.append((max(0,t-0.15) if t>0 else 0,min(d,a+0.15)))
    t=b
if d-t>0.05: keep.append((max(0,t-0.15),d))
print(json.dumps(keep)); print(sum(b-a for a,b in keep),'of',d,file=sys.stderr)
