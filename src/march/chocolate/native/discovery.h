/* The enum is shared with march/discovery.py. A state is computed on visible bytes only. */
enum { LAG, AGE, ALIGNED, RUN, BEFORE, PAIR, ALIGNED_PAIR, TRUST };
enum { CLASSES = 16, COPY_FLAG = 8, CLASS_FLAG = 16, FALLBACK_FLAG = 32, PROTECTED_FLAG = 64, LOCAL_WITNESS_FLAG = 128 };

typedef struct {
    uint16_t operation, argument, limit;
    const uint16_t *ends;
    const uint8_t *symbols;
    const float *deltas;
} Relation;

typedef struct SeriesPlanTag SeriesPlan;

typedef struct {
    const Relation *rules;
    size_t count;
    const uint8_t *classes;
    const SeriesPlan *series;
    int ordered;
    int line_fallback;
} Discovery;

static inline int anchor_age(const uint8_t *end, int width, int anchor) {
    const uint8_t *p = end;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    while (p-end+width>=16) {
        p-=16;
        uint8x16_t eq=vceqq_u8(vld1q_u8(p),vdupq_n_u8(anchor));
        uint64_t bits=vget_lane_u64(vreinterpret_u64_u8(
            vshrn_n_u16(vreinterpretq_u16_u8(eq),4)),0);
        if (bits) return (int)(end-p)-(63-__builtin_clzll(bits))/4;
    }
#endif
    while (p>end-width) if (*--p==anchor) return (int)(end-p);
    return 0;
}

#include "series.h"
#include "ordered_records.h"

/* Find the continuation at the same column of a prior complete line. */
static inline int line_continuation(const uint8_t *end,int width,const int *last,int pos,int *rejected) {
    if (last && *rejected==last['\n']) return -1;
    int age=last ? (last['\n'] ? pos-last['\n']+1 : 0) : anchor_age(end,width,'\n');
    if (age<2 || age>9 || age>=width) return -1;
    const uint8_t *prefix=end-age+1, *start=end-width;
    if (*prefix!='.' && *prefix!='\\' && *prefix!='\'') {
        if (last) *rejected=last['\n'];
        return -1;
    }
    int length=age-1;
    const uint8_t *cursor=prefix-1;
    for (int lines=0;lines<6 && cursor>start;++lines) {
        int gap=anchor_age(cursor,(int)(cursor-start),'\n');
        if (!gap) break;
        const uint8_t *previous=cursor-gap+1;
        if (gap>length+1 && !memcmp(previous,prefix,length)) return previous[length];
        cursor-=gap;
    }
    /* A longer prefix cannot revive a line that already failed to match. */
    if (last) *rejected=last['\n'];
    return -1;
}

static inline int relation_state(const uint8_t *end, int width, uint16_t operation,
                                 uint16_t arg, uint16_t limit, const uint8_t *classes,
                                 const int *last, const int *previous, int pos) {
    if (operation==LAG) return end[-arg];
    if (operation==PAIR) {
        if (limit==1) return hash_key((unsigned)end[-1]*256+end[-arg])&255;
        return classes[end[-1]]*CLASSES+classes[end[-arg]];
    }
    if (operation==AGE || operation==ALIGNED || operation==ALIGNED_PAIR) {
        int age=last ? pos-last[arg]+1 : anchor_age(end,width,arg);
        if (last && (!last[arg] || age>width)) age=0;
        if (operation==AGE) return age>limit ? limit : age;
        if (!age || age==width) return 0;
        int gap=previous ? last[arg]-previous[arg] : anchor_age(end-age,width-age,arg);
        if (!gap || gap>width-age || (previous && !previous[arg])) return 0;
        if (operation==ALIGNED_PAIR)
            return 1+classes[end[-1]]*CLASSES+classes[end[-gap]];
        return end[-gap]+1;
    }
    int n=1, group=classes[end[-1]];
    if (operation==RUN) {
        while (n<limit && n<width && classes[end[-1-n]]==group) ++n;
        return group*(limit+1)+n;
    }
    while (n<width && classes[end[-1-n]]==group) ++n;
    return n==width ? 256 : end[-1-n];
}

/* Match evidence comes from the backbone before any learned corrections. */
static inline int trust_state(int code, int mode, int group) {
    if (code<0) return 0;
    int length=code/240, distance=(code/60)%4;
    int relative=(code%12)/3, local=(code/12)%5;
    int band=length<4 ? length-1 : length<8 ? 3 : 4;
    if (mode==0) return 1+((band*4+distance)*4+relative)*3+code%3;
    if (mode==1) return 1+(band*4+relative)*5+local;
    return 1+(relative*4+distance)*16+group;
}

void discovery_trust_states(const uint8_t *x, int width, size_t n, int mode,
                            const int *codes, const uint8_t *classes, uint16_t *out) {
    for (size_t i=0;i<n;++i)
        out[i]=trust_state(codes[2*i],mode,classes[x[(i+1)*width-1]]);
}

void discovery_states(const uint8_t *x, int width, size_t n, uint16_t operation,
                      uint16_t arg, uint16_t limit, const uint8_t *classes, uint16_t *out) {
    for (size_t i=0; i<n; ++i)
        out[i]=relation_state(x+i*width+width,width,operation,arg,limit,classes,NULL,NULL,0);
}

void discovery_sum(const float *p, const uint16_t *state, size_t n, double *s) {
    for (size_t i=0; i<n; ++i) {
        double *row=s+state[i]*256;
        for (int j=0;j<256;++j) row[j]+=p[i*256+j];
    }
}

static inline int copy_is_outranked(const float *p, int sym) {
    float value=p[sym];
#if defined(__aarch64__) && defined(__AARCH64EL__)
    float32x4_t threshold=vdupq_n_f32(value);
    for (int i=0;i<256;i+=16) {
        uint32x4_t a=vcgtq_f32(vld1q_f32(p+i),threshold);
        uint32x4_t b=vcgtq_f32(vld1q_f32(p+i+4),threshold);
        uint32x4_t c=vcgtq_f32(vld1q_f32(p+i+8),threshold);
        uint32x4_t d=vcgtq_f32(vld1q_f32(p+i+12),threshold);
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(a,b),vorrq_u32(c,d)))) return 1;
    }
    for (int i=0;i<sym;++i) if (p[i]==value) return 1;
#else
    for (int i=0;i<256;++i) if (p[i]>value || (i<sym && p[i]==value)) return 1;
#endif
    return 0;
}

/* Use the normalized maximum for the comparison so float32 rounding ties
   still select the same first byte as argmax on the full distribution. */
static inline uint8_t discovery_first_max(const float *p, float scale) {
    float maximum=0.f;
#if defined(__aarch64__) && defined(__AARCH64EL__)
    float32x4_t a=vdupq_n_f32(0), b=a, c=a, d=a;
    for (int i=0;i<256;i+=16) {
        a=vmaxq_f32(a,vld1q_f32(p+i));
        b=vmaxq_f32(b,vld1q_f32(p+i+4));
        c=vmaxq_f32(c,vld1q_f32(p+i+8));
        d=vmaxq_f32(d,vld1q_f32(p+i+12));
    }
    maximum=vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d)));
    float32x4_t target=vdupq_n_f32(maximum*scale);
    for (int i=0;i<256;i+=4) {
        uint32x4_t matches=vceqq_f32(vmulq_n_f32(vld1q_f32(p+i),scale),target);
        if (vmaxvq_u32(matches))
            for (int j=i;j<i+4;++j) if (p[j]*scale==maximum*scale) return j;
    }
#else
    for (int i=0;i<256;++i) if (p[i]>maximum) maximum=p[i];
    for (int i=0;i<256;++i) if (p[i]*scale==maximum*scale) return i;
#endif
    return 0;
}

static inline void discover_correct(float *out, const uint8_t *end, int width, int code, int sym, float total,
                                    const Discovery *model, const int *last,
                                    const int *previous, int pos, uint8_t *prediction, int ordered_backoff,
                                    int *rejected_line) {
    for (size_t i=0; i<model->count; ++i) {
        const Relation *r=model->rules+i;
        int operation=r->operation&7;
        int state=operation==TRUST ? trust_state(code,r->argument,model->classes[end[-1]]) :
            relation_state(end,width,operation,r->argument,r->limit,
                                 model->classes,last,previous,pos);
        if (r->operation&COPY_FLAG) {
            if (sym>=0) {
                int symbol=r->operation&CLASS_FLAG ? model->classes[sym] : sym;
                for (uint16_t j=r->ends[state]; j<r->ends[state+1]; ++j) {
                    if (r->symbols[j]!=symbol) continue;
                    float delta=out[sym]*r->deltas[j];
                    out[sym]+=delta;
                    total+=delta;
                    break;
                }
            }
            continue;
        }
        if (r->operation&LOCAL_WITNESS_FLAG) {
            if (sym<0) continue;
            float copy_score=out[sym];
            for (uint16_t j=r->ends[state]; j<r->ends[state+1]; ++j) {
                uint8_t symbol=r->symbols[j];
                float value=out[symbol];
                if (value>copy_score || (value==copy_score && symbol<sym)) {
                    float delta=value*r->deltas[j];
                    out[symbol]+=delta;
                    total+=delta;
                }
            }
            continue;
        }
        if ((r->operation&PROTECTED_FLAG) &&
            (sym<0 || r->ends[state]==r->ends[state+1] || !copy_is_outranked(out,sym))) continue;
        for (uint16_t j=r->ends[state]; j<r->ends[state+1]; ++j) {
            uint8_t symbol=r->symbols[j];
            if ((r->operation&FALLBACK_FLAG) && (sym<0 || symbol==sym)) continue;
            float delta=out[symbol]*r->deltas[j];
            out[symbol]+=delta;
            total+=delta;
        }
    }
    if (model->line_fallback && !ordered_backoff && end[-1]!='\n') {
        int candidate=line_continuation(end,width,last,pos,rejected_line);
        if (candidate>=0) {
            float delta=15.f*out[candidate];
            out[candidate]+=delta;
            total+=delta;
        }
    }
    float scale=1.f/total;
    int eligible=model->series && sym>=0 && (model->series->eligible[(end[-1]<<5)+(sym>>3)]&(1u<<(sym&7)));
    if (ordered_backoff && !eligible) return;
    if (prediction && !eligible) {
        *prediction=discovery_first_max(out,scale);
        return;
    }
    for (int j=0; j<256; ++j) out[j]*=scale;
    if (eligible) {
        const SeriesPlan *plan=model->series;
        for (int i=plan->ends[end[-1]]; i<plan->ends[end[-1]+1]; ++i) {
            int next=series_proposal(end,width,sym,plan->rules+i);
            if (next<0) continue;
            if (!copy_is_outranked(out,sym)) {
                float old=out[next];
                out[next]=__builtin_nextafterf(out[sym],__builtin_inff());
                out[sym]=old;
            }
            break;
        }
    }
    if (prediction) *prediction=discovery_first_max(out,1.f);
}

void discovery_baseline(const float *p, const uint8_t *targets, const uint8_t *winners,
                        size_t n, float *losses, uint8_t *runners) {
    for (size_t i=0; i<n; ++i,p+=256) {
        int first=winners[i], second=first==0 ? 1 : 0;
        for (int byte=0; byte<256; ++byte)
            if (byte!=first && p[byte]>p[second]) second=byte;
        runners[i]=second;
        losses[i]=-__builtin_log2f(p[targets[i]]);
    }
}

static void assess_copy(const float *p, const uint16_t *state, const int *copy,
                        const uint8_t *classes, const uint8_t *targets,
                        const uint8_t *winners, const float *losses, const uint8_t *runners,
                        size_t n, const Relation *r, double *totals, const uint8_t *alternatives) {
    int by_class=r->operation&CLASS_FLAG;
    int stride=by_class ? CLASSES : 256;
    float table[257*256];
    memset(table,0,257*stride*sizeof(float));
    for (int group=0; group<257; ++group)
        for (uint16_t j=r->ends[group]; j<r->ends[group+1]; ++j)
            table[group*stride+r->symbols[j]]=r->deltas[j];
    for (size_t i=0; i<n; ++i,p+=alternatives ? 3 : 256) {
        int sym=copy[2*i+1], y=targets[i], choice=winners[i];
        float loss=losses ? losses[i] : 0;
        float multiplier=sym<0 ? 0 : table[state[i]*stride+(by_class ? classes[sym] : sym)];
        if (multiplier!=0) {
            float copied=alternatives ? p[0] : p[sym];
            float delta=copied*multiplier;
            float value=copied+delta;
            int other=alternatives ? alternatives[i] : (sym==choice ? runners[i] : choice);
            float second=alternatives ? p[1] : p[other];
            choice=value>second || (value==second && sym<other) ? sym : other;
            if (losses) {
                float truth=y==sym ? value : (alternatives ? p[2] : p[y]);
                loss=-__builtin_log2f(truth/(1.f+delta));
            }
        }
        totals[0]+=choice==y;
        totals[1]+=loss;
    }
}

void discovery_assess_copy(const float *p, const uint16_t *state, const int *copy,
                           const uint8_t *classes, const uint8_t *targets,
                           const uint8_t *winners, const float *losses, const uint8_t *alternatives,
                           size_t n, const Relation *r, double *totals) {
    assess_copy(p,state,copy,classes,targets,winners,losses,NULL,n,r,totals,alternatives);
}

/* Score a non-copy update against full or indexed validation rows. */
static inline void assess_distribution(const float *probabilities, const uint16_t *state,
                                       const int *copy, const uint8_t *targets,
                                       const uint8_t *winners, const float *losses, size_t n,
                                       const Relation *r, double *totals, const uint32_t *rows) {
    for (size_t jrow=0; jrow<n; ++jrow) {
        size_t i=rows ? rows[jrow] : jrow;
        const float *p=probabilities+i*256;
        int group=state[i], y=targets[i], winner=winners[i], sym=copy[2*i+1];
        int fallback=r->operation&FALLBACK_FLAG;
        uint16_t lo=r->ends[group], hi=r->ends[group+1];
        if (lo==hi || (fallback && sym<0) || ((r->operation&(PROTECTED_FLAG|LOCAL_WITNESS_FLAG)) && winner==sym)) {
            totals[0]+=winner==y;
            if (losses) totals[1]+=losses[i];
            continue;
        }
        int choice=winner;
        float truth=p[y], best=p[winner], total=1.f;
        int demoted=0;
        for (uint16_t j=lo; j<hi; ++j) {
            int byte=r->symbols[j];
            if (fallback && byte==sym) continue;
            if ((r->operation&LOCAL_WITNESS_FLAG) &&
                !(p[byte]>p[sym] || (p[byte]==p[sym] && byte<sym))) continue;
            float delta=p[byte]*r->deltas[j];
            float value=p[byte]+delta;
            total+=delta;
            if (byte==y) truth=value;
            if (byte==winner && delta<0) demoted=1;
            if (value>best || (value==best && byte<choice)) {
                best=value;
                choice=byte;
            }
        }
        if (demoted && choice==winner) {
            float values[256];
            memcpy(values,p,sizeof values);
            for (uint16_t j=lo; j<hi; ++j) {
                int byte=r->symbols[j];
                if (fallback && byte==sym) continue;
                if ((r->operation&LOCAL_WITNESS_FLAG) &&
                    !(p[byte]>p[sym] || (p[byte]==p[sym] && byte<sym))) continue;
                values[byte]+=values[byte]*r->deltas[j];
            }
            choice=0;
            for (int byte=1; byte<256; ++byte)
                if (values[byte]>values[choice]) choice=byte;
        }
        totals[0]+=choice==y;
        if (losses)
            totals[1]+=total==1.f && truth==p[y] ? losses[i] : -__builtin_log2f(truth/total);
    }
}

void discovery_assess(const float *p, const uint16_t *state, const int *copy, const uint8_t *classes,
                      const uint8_t *targets, const uint8_t *winners, const float *losses,
                      const uint8_t *runners, size_t n, const Relation *r, double *totals) {
    if (r->operation&COPY_FLAG)
        assess_copy(p,state,copy,classes,targets,winners,losses,runners,n,r,totals,NULL);
    else
        assess_distribution(p,state,copy,targets,winners,losses,n,r,totals,NULL);
}

void discovery_assess_subset(const float *p, const uint16_t *state, const int *copy,
                             const uint8_t *targets, const uint8_t *winners, const float *losses,
                             size_t n, const Relation *r, double *totals, const uint32_t *rows) {
    assess_distribution(p,state,copy,targets,winners,losses,n,r,totals,rows);
}

/* Fit a correction by counting wins and losses against the current winner.
   Only the copied byte is excluded from the alternative distribution. */
void discovery_promote(const float *p, const uint16_t *states, const int *codes,
                       const uint8_t *targets, const uint8_t *winners, size_t n,
                       const float *deltas, size_t steps, double cost, int protect, double *scores) {
    for (size_t i=0;i<n;++i,p+=256) {
        int copy=codes[2*i+1], target=targets[i], winner=winners[i];
        if (copy<0 || (protect && copy==winner)) continue;
        size_t row=states[i]*256;
        float best=p[winner];
        if (target!=winner) {
            if (target==copy) continue;
            if (protect==2 && !(p[target]>p[copy] || (p[target]==p[copy] && target<copy))) continue;
            for (size_t j=0;j<steps;++j) {
                float value=p[target]+p[target]*deltas[j];
                if (value>best || (value==best && target<winner)) scores[(row+target)*steps+j]++;
            }
        } else {
            double weight=target==copy ? cost : 1.;
            float lower=best/(1.f+deltas[steps-1]);
            for (int symbol=0;symbol<256;++symbol) {
                if (symbol==copy || symbol==winner || p[symbol]<lower*.999999f) continue;
                if (protect==2 && !(p[symbol]>p[copy] || (p[symbol]==p[copy] && symbol<copy))) continue;
                for (size_t j=0;j<steps;++j) {
                    float value=p[symbol]+p[symbol]*deltas[j];
                    if (value>best || (value==best && symbol<winner)) scores[(row+symbol)*steps+j]-=weight;
                }
            }
        }
    }
}

/* Record each row's first winning scale once, independent of its relation state. */
size_t discovery_promotion_events(const float *p, const int *codes, const uint8_t *targets,
                                  const uint8_t *winners, size_t n, const float *deltas,
                                  size_t steps, int protect, uint32_t *rows, uint16_t *events,
                                  size_t capacity) {
    size_t count=0;
    for (size_t i=0;i<n;++i,p+=256) {
        int copy=codes[2*i+1], target=targets[i], winner=winners[i];
        if (copy<0 || (protect && copy==winner)) continue;
        int hit=target==winner;
        float best=p[winner], lower=best/(1.f+deltas[steps-1]);
        for (int symbol=hit ? 0 : target;symbol<(hit ? 256 : target+1);++symbol) {
            if (symbol==copy || symbol==winner || (hit && p[symbol]<lower*.999999f)) continue;
            if (protect==2 && !(p[symbol]>p[copy] || (p[symbol]==p[copy] && symbol<copy))) continue;
            for (size_t j=0;j<steps;++j) {
                float value=p[symbol]+p[symbol]*deltas[j];
                if (value>best || (value==best && symbol<winner)) {
                    if (count<capacity) {
                        rows[count]=(uint32_t)i;
                        events[count]=(symbol*steps+j)*2+hit;
                    }
                    ++count;
                    break;
                }
            }
        }
    }
    return count;
}
