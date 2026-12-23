/* Partition the visible suffix into line and token states. No lookahead. */
static inline int word(uint8_t b) {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') ||
           (b >= '0' && b <= '9') || b == '_';
}

static inline void features(const uint8_t *x, int width, uint8_t *f) {
    int i = width, n = 0;
    while (i && x[i-1]==' ') --i;
    if (i && x[i-1]=='\n') {
        int j = i-1;
        while (j && x[j-1]!='\n') --j;
        int k = j;
        while (k<i-1 && x[k]==' ') ++k;
        int diff = width-i-(k-j) - (i>=2 && x[i-2]==':' ? 4 : 0);
        f[0] = diff < -4 ? 0 : diff < 0 ? 1 : diff==0 ? 2 : diff<4 ? 3 : diff==4 ? 4 : 5;
        f[1] = 0;
        f[2] = 0;
        return;
    }
    int last = x[width-1];
    while (width>n && word(x[width-n-1])) ++n;
    int before = n<width ? x[width-n-1] : 0;
    f[1] = n ? (n<8 ? n : 8) : last==' ' ? 9 : last=='.' ? 10 : 11;
    f[2] = n ? (before=='.' ? 1 : before==' ' ? 2 : before=='(' ? 3 :
                before=='\'' ? 4 : before=='"' ? 5 : 6) : 0;
    int mode = 6;
    for (int j=i-1; j>=0; --j) {
        int ch = x[j];
        if (ch=='\n') break;
        if (ch=='#') { mode=7; break; }
        if (mode==6) {
            if (ch=='(') mode=8;
            if (ch=='[') mode=9;
            if (ch=='\'') mode=10;
            if (ch=='"') mode=11;
            if (ch==')' || ch==']') mode=12;
        }
    }
    f[0] = mode;
}

void residual_features(const uint8_t *x, int width, size_t n, uint8_t *out) {
    for (size_t i=0; i<n; ++i) features(x+i*width,width,out+3*i);
}

void residual_sum(const float *p, const uint8_t *f, size_t n, double *s) {
    for (size_t i=0; i<n; ++i)
        for (int j=0; j<128; ++j) s[f[i]*128+j]+=p[i*128+j];
}

/* Gate corrections distinguish a partial word from a matched boundary. */
static inline void groups(const uint8_t *x, int width, const uint8_t *f,
                          int code, int sym, uint8_t *out) {
    int length = code/240;
    int n = f[1] >= 9 ? 0 : f[1];
    if (n==8) while (n<width && n<=length && word(x[width-n-1])) ++n;
    int kind = !n ? 0 : length<n ? 1 : length==n ? 2 : 3;
    int category = sym==' ' ? 0 : sym=='\n' ? 1 : word(sym) ? 2 : 3;
    out[0] = kind*4+category;
    out[1] = f[0]*4+category;
    out[2] = length<8 ? length : 8;
}

void residual_groups(const uint8_t *x, int width, size_t n, const uint8_t *f,
                     const int *codes, uint8_t *out) {
    for (size_t i=0; i<n; ++i)
        groups(x+i*width,width,f+3*i,codes[2*i],codes[2*i+1],out+3*i);
}

typedef struct {
    uint16_t *slots;
    uint32_t mask;
    const float *prefix;
    const uint16_t *direct;
} Index;

static inline uint32_t hash_key(uint32_t k) {
    k *= 2654435769u;
    return k ^ (k>>16);
}

void residual_index(const Level *l, const Index *ix, size_t depth) {
    for (size_t d=0;d<depth;++d) {
        uint16_t *slots = ix[d].slots;
        uint32_t mask = ix[d].mask;
        for (uint32_t i=0;i<l[d].size;++i) {
            uint32_t k=hash_key(l[d].keys[i])&mask;
            while (slots[k]) k=(k+1)&mask;
            slots[k]=i+1;
        }
    }
}

static inline void correct(float *out, const uint8_t *x, int width, int code,
                           int sym, const float *factors, const float *adjust) {
    uint8_t f[3], g[3];
    features(x,width,f);
    if (sym>=0) {
        groups(x,width,f,code,sym,g);
        out[sym]*=adjust[g[0]]*adjust[64+g[1]]*adjust[128+g[2]];
    }
    const float *a=factors+128*f[0], *b=factors+128*(13+f[1]), *c=factors+128*(26+f[2]);
    for (int j=0;j<128;++j) out[j]*=a[j]*b[j]*c[j];
    float sums[16]={0};
    for (int j=0;j<256;j+=16)
        for (int k=0;k<16;k++) sums[k]+=out[j+k];
#if defined(__aarch64__) && defined(__AARCH64EL__)
    float total=vaddvq_f32(vaddq_f32(vaddq_f32(vld1q_f32(sums),vld1q_f32(sums+4)),
                                    vaddq_f32(vld1q_f32(sums+8),vld1q_f32(sums+12))));
#else
    float total=0;
    for (int k=0;k<16;++k) total+=sums[k];
#endif
    float scale=1.f/total;
    for (int j=0;j<256;++j) out[j]*=scale;
}
