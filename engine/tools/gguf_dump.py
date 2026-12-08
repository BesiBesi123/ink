"""Dependency-free GGUF reader: metadata and tensor table. Reference for inkcpp's Rust loader."""
import struct, sys, collections
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
GT = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',
      16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',
      28:'F64',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0',39:'MXFP4',40:'NVFP4'}
def read(path, want_tokens=False):
    f = open(path, 'rb')
    def u(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]
    def s(): return f.read(u('Q')).decode('utf8', 'replace')
    def val(t):
        if t == 8: return s()
        if t == 9:
            et, n = u('I'), u('Q')
            if et == 8: return [s() for _ in range(n)]
            return [u(T[et]) for _ in range(n)]
        return u(T[t])
    assert f.read(4) == b'GGUF'
    ver, nt, nkv = u('I'), u('Q'), u('Q')
    meta = {}
    for _ in range(nkv):
        k = s(); meta[k] = val(u('I'))
    tensors = []
    for _ in range(nt):
        name = s(); nd = u('I'); shape = [u('Q') for _ in range(nd)]; ty = u('I'); off = u('Q')
        tensors.append((name, shape, GT.get(ty, ty), off))
    align = meta.get('general.alignment', 32)
    data = (f.tell() + align - 1) // align * align
    return ver, meta, tensors, data
if __name__ == '__main__':
    ver, meta, tensors, data = read(sys.argv[1])
    print('GGUF v', ver, 'tensors', len(tensors), 'data offset', data)
    for k, v in meta.items():
        if isinstance(v, list) and len(v) > 64: print(f'{k} = [{len(v)} items]'); continue
        if k == 'tokenizer.chat_template': print(k, '= <', len(v), 'chars>'); continue
        print(k, '=', v)
    c = collections.Counter(t[2] for t in tensors); print(dict(c))
    pat = sys.argv[2] if len(sys.argv) > 2 else '.6.'
    for t in tensors:
        if pat in t[0] or t[0].startswith(('token', 'output')): print(t[0], t[2], t[1])
