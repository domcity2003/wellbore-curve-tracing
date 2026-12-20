import sys, numpy as np, cv2
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, "src"); Image.MAX_IMAGE_PIXELS = None
import tracer3 as T
for wid in sys.argv[1:]:
    m = np.asarray(Image.open(f"data/train_masks_b12/{wid}.png")) > 0; H, W = m.shape
    ys, xs = np.nonzero(T.skeleton(m)); n = len(ys); key = ys.astype(np.int64)*W+xs
    ea, eb = [], []
    for dy, dx in ((0,1),(1,-1),(1,0),(1,1)):
        ok=(xs+dx>=0)&(xs+dx<W)&(ys+dy<H); nk=key[ok]+dy*W+dx; pos=np.searchsorted(key,nk); pos[pos>=n]=n-1; hit=key[pos]==nk
        ea.append(np.flatnonzero(ok)[hit]); eb.append(pos[hit])
    a=np.concatenate(ea); b=np.concatenate(eb)
    sk=np.zeros((H+2,W+2),bool); sk[ys+1,xs+1]=True
    ring=[(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    nb=np.stack([sk[ys+1+dy,xs+1+dx] for dy,dx in ring],1); junc=(~nb&np.roll(nb,-1,1)).sum(1)>=3
    nc,comp=connected_components(coo_matrix((np.ones(len(a),np.int8),(a,b)),shape=(n,n)),directed=False)
    size=np.bincount(comp); jn=np.bincount(comp,weights=junc)
    big=np.flatnonzero(size>=500)
    print(wid, "comps>=500px:", [(int(size[c]), round(1000*jn[c]/size[c],1)) for c in big[:12]])
