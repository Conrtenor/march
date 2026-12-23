/* Causal evidence from an ordered, single-token record stream. */
enum { RECORDS = 12, MAX_WORD = 48 };

typedef struct {
    int boundary, count;
    uint16_t offsets[RECORDS], lengths[RECORDS];
} OrderedRecords;

static inline int record_byte(unsigned b) {
    return b=='\n' || (b|32u)-'a'<26;
}

/* Age of the most recent byte that cannot occur in this record format. */
static inline int record_break(const uint8_t *end, int width) {
    const uint8_t *p=end;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    while (p-end+width>=16) {
        p-=16;
        uint8x16_t raw=vld1q_u8(p);
        uint8x16_t folded=vorrq_u8(raw,vdupq_n_u8(32));
        uint8x16_t letters=vcltq_u8(vsubq_u8(folded,vdupq_n_u8('a')),vdupq_n_u8(26));
        uint8x16_t bad=vmvnq_u8(vorrq_u8(letters,vceqq_u8(raw,vdupq_n_u8('\n'))));
        uint64_t bits=vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(bad),4)),0);
        if (bits) return (int)(end-p)-(63-__builtin_clzll(bits))/4;
    }
#endif
    while (p>end-width) if (!record_byte(*--p)) return (int)(end-p);
    return 0;
}

static inline int record_order(const uint8_t *a,int na,const uint8_t *b,int nb) {
    for (int i=0;i<na && i<nb;++i) {
        int first=a[i]|32, second=b[i]|32;
        if (first!=second) return first-second;
    }
    return na-nb;
}

static inline void ordered_records(OrderedRecords *records,const uint8_t *word,const uint8_t *start) {
    records->count=0;
    if (word<=start) return;
    const uint8_t *cursor=word-1;
    while (cursor>start && records->count<RECORDS) {
        int gap=anchor_age(cursor,(int)(cursor-start),'\n');
        if (gap<=1 || gap>MAX_WORD+1) break;
        int i=records->count++;
        records->offsets[i]=(uint16_t)(word-cursor+gap-1);
        records->lengths[i]=(uint16_t)(gap-1);
        cursor-=gap;
    }
    if (records->count<3) { records->count=0; return; }
    const uint8_t *a=word-records->offsets[2], *b=word-records->offsets[1], *c=word-records->offsets[0];
    int first=record_order(a,records->lengths[2],b,records->lengths[1]);
    int second=record_order(b,records->lengths[1],c,records->lengths[0]);
    if (first>0 || second>0 || (!first && !second)) records->count=0;
}

static inline int ordered_copy(const OrderedRecords *records,const uint8_t *word,int length) {
    if (length>=records->lengths[0]) return -1;
    const uint8_t *previous=word-records->offsets[0];
    for (int i=0;i<length;++i) if ((word[i]|32)!=(previous[i]|32)) return -1;
    return previous[length];
}

static inline void ordered_copy_probs(float *p,const float *base,int copy,uint8_t *prediction) {
    if (prediction) { *prediction=(uint8_t)copy; return; }
    for (int i=0;i<256;++i) p[i]=.14f*base[i];
    p[copy]+=.86f;
}

enum { WORD_SYMBOLS = 53 };

static inline unsigned record_symbol(unsigned byte) {
    return byte=='\n' ? 0 : (byte<'a' ? 1+byte-'A' : 27+byte-'a');
}

static inline unsigned record_output(unsigned index) {
    return index==0 ? '\n' : (index<27 ? 'A'+index-1 : 'a'+index-27);
}

static inline void ordered_backoff(float *p,const uint8_t *end,int width,int length,
                                   const OrderedRecords *records,uint8_t *prediction) {
    const uint8_t *word=end-length;
    float neighborhood[WORD_SYMBOLS]={0}, column[WORD_SYMBOLS]={0}, suffix[WORD_SYMBOLS]={0};
    float neighborhood_sum=0, column_sum=0, suffix_sum=0, mass=0;
    for (int i=0;i<records->count;++i) {
        if (records->offsets[i]+length>=width) break;
        const uint8_t *prior=word-records->offsets[i];
        int n=records->lengths[i];
        float weight=1.f/(1.f+.22f*i);
        if (length<=n) { column[record_symbol(prior[length])]+=weight; column_sum+=weight; }
        for (int j=length>4 ? length-4 : 0;j<=n && j<=length+4;++j) {
            neighborhood[record_symbol(prior[j])]+=weight;
            neighborhood_sum+=weight;
        }
    }
    if (length) {
        /* Reuse the more specific suffix when it has appeared in this window. */
        const uint8_t *start=end-width, *cursor=word;
        while (cursor>start) {
            int age=anchor_age(cursor,(int)(cursor-start),end[-1]);
            if (!age) break;
            cursor-=age;
            int matched=1;
            while (matched<length && matched<5 && cursor-start>=matched &&
                   (cursor[-matched]|32)==(end[-1-matched]|32)) ++matched;
            float weight=(float)(1u<<(2*(matched-1)));
            suffix[record_symbol(cursor[1])]+=weight;
            suffix_sum+=weight;
        }
    }
    float scores[WORD_SYMBOLS];
    for (int i=0;i<WORD_SYMBOLS;++i) {
        scores[i]=p[record_output(i)];
        mass+=scores[i];
    }
    float c=column_sum ? .10f/column_sum : 0;
    float s=suffix_sum ? .20f/suffix_sum : 0;
    float prior=.20f+(!column_sum ? .10f : 0)+(!suffix_sum ? .20f : 0)+(!neighborhood_sum ? .50f : 0);
    float h=neighborhood_sum ? .50f/neighborhood_sum : 0;
    prior=mass>0 ? prior/mass : 0;
    const float floor=.000001f;
    const float mixture=1.f-256*floor;
    float best=-1;
    unsigned winner=0;
    if (!prediction) for (int i=0;i<256;++i) p[i]=floor;
    for (int i=0;i<WORD_SYMBOLS;++i) {
        float value=floor+mixture*(prior*scores[i]+c*column[i]+s*suffix[i]+h*neighborhood[i]);
        if (!prediction) p[record_output(i)]=value;
        else if (value>best) { best=value; winner=record_output(i); }
    }
    if (prediction) *prediction=(uint8_t)winner;
}
