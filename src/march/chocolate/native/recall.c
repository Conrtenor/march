/* Finite-window exact substring retrieval and sparse conditional prediction. */
#include <stdint.h>
#include <string.h>
#include <stddef.h>
#include <stdlib.h>
#if defined(__aarch64__) && defined(__AARCH64EL__)
#include <arm_neon.h>
#endif

typedef struct {
    uint32_t column, size;
    const uint32_t *keys;
    const uint32_t *ends;
    const uint8_t *symbols, *weights;
} Level;

#include "residual.h"
#include "discovery.h"

/* The discovery sample has at most 32768 rows. Count only the current parent
   group, then clear its occupied cells before reusing the small histograms. */
void recall_column_counts(const uint8_t *column, const uint8_t *labels,
                          const uint32_t *order, const uint32_t *ends, size_t groups,
                          uint32_t *joint, uint32_t *total) {
    uint16_t pairs[65536] = {0};
    uint16_t bytes[256] = {0};
    uint32_t start = 0;
    for (size_t group = 0; group < groups; ++group) {
        uint32_t stop = ends[group];
        if (stop == start+1) {
            joint[order[start]] = total[order[start]] = 1;
        } else {
            for (uint32_t i = start; i < stop; ++i) {
                uint32_t row = order[i];
                unsigned byte = column[row];
                ++bytes[byte];
                ++pairs[byte*256+labels[row]];
            }
            for (uint32_t i = start; i < stop; ++i) {
                uint32_t row = order[i];
                unsigned byte = column[row];
                total[row] = bytes[byte];
                joint[row] = pairs[byte*256+labels[row]];
            }
            for (uint32_t i = start; i < stop; ++i) {
                uint32_t row = order[i];
                unsigned byte = column[row];
                bytes[byte] = 0;
                pairs[byte*256+labels[row]] = 0;
            }
        }
        start = stop;
    }
}

/* Each longer suffix refines the shorter match. Prefer the most recent tie. */
static inline int match(const uint8_t *end, int width, int *code) {
    int best = 0, distance = 0;
    const uint8_t *base = end-width;
    int stop = width-1;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    /* Check 16 two-byte endings in parallel. Also record the nearest
       single-byte hit in case the longer suffix is absent. */
    while (stop >= 17 && stop>best && best<32) {
        stop -= 16;
        uint8x16_t one = vceqq_u8(vld1q_u8(base+stop),vdupq_n_u8(end[-1]));
        if (!best) {
            uint64_t singles = vget_lane_u64(vreinterpret_u64_u8(
                vshrn_n_u16(vreinterpretq_u16_u8(one),4)),0);
            if (singles) {
                best = 1;
                distance = width-1-stop-(63-__builtin_clzll(singles))/4;
            }
        }
        uint8x16_t two = vandq_u8(one,vceqq_u8(vld1q_u8(base+stop-1),vdupq_n_u8(end[-2])));
        uint64_t hits = vget_lane_u64(vreinterpret_u64_u8(
            vshrn_n_u16(vreinterpretq_u16_u8(two),4)),0);
        while (hits && best<32) {
            int lane = (63-__builtin_clzll(hits))/4;
            hits &= (UINT64_C(1)<<(lane*4))-1;
            int at = stop+lane;
            if (at<best) break;
            if (base[at-best]!=end[-1-best]) continue;
            int n = 2;
            while (n<=at && n<32 && base[at-n]==end[-1-n]) ++n;
            if (n>best) { best=n; distance=width-1-at; }
        }
    }
#endif
    for (int at=stop-1; at>=best && best<32; --at) {
        if (base[at]!=end[-1] || base[at-best]!=end[-1-best]) continue;
        int n = 1;
        while (n<=at && n<32 && base[at-n]==end[-1-n]) ++n;
        if (n>best) { best=n; distance=width-1-at; }
    }
    if (!distance) return -1;
    int band = distance <= 8 ? 0 : distance <= 32 ? 1 : distance <= 96 ? 2 : 3;
    *code = (best < 16 ? best : 16)*4 + band;
    return end[-distance];
}

/* For consecutive windows, link equal two-byte endings. Traversal goes
   backwards so the most recent match wins ties. Never inspect future bytes. */
typedef struct {
    int last[256], previous[256], pair[512], prev[1024];
    int pos;
} Chain;

static inline int bucket(const uint8_t *p) {
    return (p[-1]*113u ^ p[0]) & 511;
}

static inline void push(Chain *c, const uint8_t *p, int track) {
    int pos = ++c->pos;
    if (track) c->previous[*p]=c->last[*p];
    c->last[*p] = pos;
    if (pos>1) {
        int h = bucket(p);
        c->prev[pos&1023] = c->pair[h];
        c->pair[h] = pos;
    }
}

static inline int linked(Chain *c, const uint8_t *end, int width, int *code, int track) {
    const uint8_t *p = end-1;
    int now = c->pos+1;
    int distance = now-c->last[*p];
    int best = c->last[*p] && distance<width ? 1 : 0;
    if (best) {
        for (int at=c->pair[bucket(p)]; at && now-at+best<width; at=c->prev[at&1023]) {
            int gap = now-at;
            const uint8_t *q = p-gap;
            if (*q!=*p || q[-1]!=p[-1] || q[-best]!=p[-best]) continue;
            int n = 2;
            while (n<32 && n+gap<width && q[-n]==p[-n]) ++n;
            if (n>best) {
                best=n;
                distance=gap;
                if (n==32) break;
            }
        }
    }
    push(c,p,track);
    if (!best) return -1;
    int band = distance <= 8 ? 0 : distance <= 32 ? 1 : distance <= 96 ? 2 : 3;
    *code = (best < 16 ? best : 16)*4 + band;
    return end[-distance];
}

void recall_stream_copies(const uint8_t *stream, size_t n, int width, int16_t *out) {
    Chain chain = {0};
    for (int i = 0; i < width-1; ++i) push(&chain,stream+i,0);
    const uint8_t *end = stream+width;
    for (size_t i = 0; i < n; ++i) {
        int code;
        out[i] = linked(&chain,end+i,width,&code,0);
    }
}

void recall_stream_states(uint16_t *states, const uint8_t *column, size_t n,
                          const uint16_t *lookup, int first) {
    if (first) {
        for (size_t i=0; i<n; ++i) states[i]=lookup[column[i]];
        return;
    }
    for (size_t i=0; i<n; ++i) {
        uint32_t state=states[i];
        if (state) states[i]=lookup[state*256+column[i]];
    }
}

typedef struct { uint32_t key, count; } Transition;

int recall_stream_counts(const uint8_t *column, const uint8_t *labels, const uint8_t *weights,
                         const uint16_t *states, size_t n, Transition *table, size_t slots) {
    if (!states) {
        for (size_t i=0; i<n; ++i)
            table[(unsigned)column[i]*256+labels[i]].count+=weights ? weights[i] : 1;
        return 1;
    }
    size_t free_slots=slots/2;
    for (size_t i=0; i<n; ++i) {
        uint32_t state=states[i];
        if (!state) continue;
        uint32_t key=(state<<16)|((uint32_t)column[i]<<8)|labels[i];
        size_t slot=hash_key(key)&(slots-1);
        while (table[slot].count && table[slot].key!=key) slot=(slot+1)&(slots-1);
        if (!table[slot].count) {
            if (!free_slots) return 0;
            --free_slots;
            table[slot].key=key;
        }
        table[slot].count+=weights ? weights[i] : 1;
    }
    return 1;
}

static inline void predict(const Level *levels, size_t depth, const float *base,
                    const float *gate, int width, int history,
                    const uint8_t *x, size_t n, float *out, int *codes, const uint8_t *adaptive,
                    const Index *index, const float *factors, const float *adjust,
                    const Discovery *discovery, uint8_t *predictions) {
    Chain c;
    int consecutive = n>=4 && history>1 && history<=1024 && n<1000000000;
    for (size_t i=1;consecutive && i<n;i++)
        consecutive = memcmp(x+i*width-history+1,x+(i+1)*width-history,history-1)==0;
    if (consecutive) {
        memset(&c,0,sizeof c);
        for (int i=width-history; i<width-1; ++i) push(&c,x+i,discovery!=NULL);
    }
    int use_records=discovery && discovery->ordered && width>=64;
    if (use_records && consecutive && n<=(size_t)width && record_break(x+width,width-(int)n+1))
        use_records=0;
    int forbidden=-1;
    if (use_records && consecutive) {
        int age=record_break(x+width,width);
        if (age) forbidden=width-age;
    }
    OrderedRecords records={.boundary=-1024};
    int rejected_line=-1;
    /* A small batch-local cache shares table lookups between identical
       selected bytes. Retrieval remains row-specific and is never cached. */
    enum { slots = 32 };
    uint32_t used = 0;
    uint64_t tags[slots];
    float cached[slots][256], maxima[slots];
    for (size_t i=0;i<n;i++,x+=width,out+=predictions ? 0 : 256) {
        int record_length=-1, record_copy=-1;
        const uint8_t *end=x+width;
        if (use_records) {
            int clean;
            if (consecutive) {
                if (!record_byte(end[-1])) forbidden=(int)i+width-1;
                clean=forbidden<(int)i;
            } else clean=!record_break(end,width);
            if (clean) {
                int age=end[-1]=='\n' ? 1 : consecutive && c.last['\n'] ? c.pos+2-c.last['\n'] : anchor_age(end,width,'\n');
                if (age && age<=MAX_WORD+1) {
                    int length=age-1, boundary=(int)i-length;
                    if (!consecutive || records.boundary!=boundary) {
                        ordered_records(&records,end-length,x);
                        records.boundary=boundary;
                    }
                    if (records.count>=3 && records.offsets[2]+length<width) {
                        record_length=length;
                        record_copy=ordered_copy(&records,end-length,length);
                    }
                }
            } else records.boundary=-1024;
        }
        if (record_copy>=0 && !codes) {
            if (consecutive) push(&c,end-1,1);
            ordered_copy_probs(out,base,record_copy,predictions ? predictions+i : NULL);
            continue;
        }
        unsigned slot = 0;
        uint64_t tag = 0;
        int use_cache = adaptive && depth<=8 && n>=16;
        float top = 0;
        if (use_cache) {
            for (size_t d=0;d<depth;++d) tag = (tag<<8) | x[levels[d].column];
            slot = (unsigned)((tag * UINT64_C(11400714819323198485)) >> 59);
        }
        uint32_t bit = UINT32_C(1)<<slot;
        if (use_cache && (used&bit) && tags[slot]==tag) {
            memcpy(out,cached[slot],256*sizeof(float));
            top = maxima[slot];
        } else {
            uint32_t state = 0;
            /* Pre-expand frequent first-level distributions once at load time. */
            if (index && depth && index->prefix) {
                uint32_t key=x[levels->column];
                uint32_t entry=index->direct[key];
                state=entry>>8;
                if (state) memcpy(out,index->prefix+(entry&255)*256,256*sizeof(float));
            }
            if (!state) memcpy(out,base,256*sizeof(float));
            for (size_t d=state ? 1 : 0;d<depth;d++) {
                const Level *l = levels+d;
                uint32_t key = state*256 + x[l->column];
                uint32_t a=0, b=l->size;
                if (index) {
                    uint32_t mask=index[d].mask, k=hash_key(key)&mask;
                    const uint16_t *slots=index[d].slots;
                    while (slots[k] && l->keys[slots[k]-1]!=key) k=(k+1)&mask;
                    if (!slots[k]) break;
                    a=slots[k]-1;
                } else while (a<b) {
                    uint32_t m = (a+b)/2;
                    if (l->keys[m]<key) a=m+1;
                    else b=m;
                }
                if (a==l->size || l->keys[a]!=key) break;
                state = a+1;
                uint32_t start = a ? l->ends[a-1] : 0, stop = l->ends[a];
                unsigned sum = 0;
                for (uint32_t j=start;j<stop;++j) sum += l->weights[j];
                float fallback = (256-sum)*(1.f/256);
                for (int j=0;j<256;j++) out[j]*=fallback;
                for (uint32_t j=start;j<stop;++j)
                    out[l->symbols[j]] += l->weights[j]*(1.f/256);
            }
            if (adaptive) {
#if defined(__aarch64__) && defined(__AARCH64EL__)
                float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
                for (int j=0; j<256; j+=16) {
                    a = vmaxq_f32(a,vld1q_f32(out+j));
                    b = vmaxq_f32(b,vld1q_f32(out+j+4));
                    c = vmaxq_f32(c,vld1q_f32(out+j+8));
                    d = vmaxq_f32(d,vld1q_f32(out+j+12));
                }
                top = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d)));
#else
                for (int j=0; j<256; ++j) if (out[j]>top) top=out[j];
#endif
            }
            if (use_cache) {
                used |= bit;
                tags[slot] = tag;
                maxima[slot] = top;
                memcpy(cached[slot],out,256*sizeof(float));
            }
        }
        int code = -1;
        int sym = consecutive ? linked(&c,x+width,history,&code,discovery!=NULL) : history>1 ? match(x+width,history,&code) : -1;
        float mass = 1.f;
        if (sym >= 0) {
            float q = out[sym];
            int bin = q<.001f ? 0 : q<.01f ? 1 : q<.05f ? 2 : q<.2f ? 3 : 4;
            code = code*5+bin;
            float w;
            if (adaptive) {
                int relative = q<top*.04f ? 0 : q<top*.2f ? 1 : q<top*.8f ? 2 : 3;
                int category = sym==32 || sym==9 || sym==10 || sym==13 ? 0 :
                               (sym>='a' && sym<='z') || (sym>='A' && sym<='Z') ||
                               (sym>='0' && sym<='9') || sym=='_' ? 1 : 2;
                code = code*12 + relative*3 + category;
                w = adaptive[code]*(1.f/256);
            } else {
                w = gate[code];
            }
            if (discovery) {
                /* Fold the copy mixture scale into the final normalization. */
                mass=1.f/(1.f-w);
                out[sym]+=w*mass;
            } else {
                for (int j=0;j<256;j++) out[j]*=1.f-w;
                out[sym]+=w;
            }
        }
        if (factors) correct(out,x,width,code,sym,factors,adjust);
        if (discovery)
            discover_correct(out,x+width,width,code,sym,mass,discovery,consecutive ? c.last : NULL,
                             consecutive ? c.previous : NULL,consecutive ? c.pos : 0,
                             predictions && record_length<0 ? predictions+i : NULL,record_length>=0,&rejected_line);
        if (record_copy>=0) ordered_copy_probs(out,base,record_copy,predictions ? predictions+i : NULL);
        else if (record_length>=0)
            ordered_backoff(out,end,width,record_length,&records,predictions ? predictions+i : NULL);
        if (codes) { codes[2*i]=code; codes[2*i+1]=sym; }
    }
}


void recall_predict(const Level *levels, size_t depth, const float *base,
                    const float *gate, int width, int history,
                    const uint8_t *x, size_t n, float *out, int *codes) {
    predict(levels,depth,base,gate,width,history,x,n,out,codes,NULL,NULL,NULL,NULL,NULL,NULL);
}

void recall_adaptive(const Level *levels, size_t depth, const float *base,
                     const uint8_t *adaptive, int width, int history,
                     const uint8_t *x, size_t n, float *out, int *codes) {
    predict(levels,depth,base,NULL,width,history,x,n,out,codes,adaptive,NULL,NULL,NULL,NULL,NULL);
}


void recall_residual(const Level *levels, size_t depth, const float *base,
                     const uint8_t *adaptive, int width, const uint8_t *x, size_t n,
                     float *out, const Index *index, const float *factors, const float *adjust) {
    predict(levels,depth,base,NULL,width,width,x,n,out,NULL,adaptive,index,factors,adjust,NULL,NULL);
}


void recall_discovery(const Level *levels, size_t depth, const float *base,
                      const uint8_t *adaptive, int width, const uint8_t *x, size_t n,
                      float *out, const Index *index, const Discovery *discovery, int *codes) {
    predict(levels,depth,base,NULL,width,width,x,n,out,codes,adaptive,index,NULL,NULL,discovery,NULL);
}

void recall_discovery_top1(const Level *levels, size_t depth, const float *base,
                           const uint8_t *adaptive, int width, const uint8_t *x, size_t n,
                           uint8_t *out, const Index *index, const Discovery *discovery) {
    float scores[256];
    predict(levels,depth,base,NULL,width,width,x,n,scores,NULL,adaptive,index,NULL,NULL,discovery,out);
}
