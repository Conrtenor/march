/* Local arithmetic continuation. Only reads the visible context of this row. */
typedef struct {
    uint8_t marker[8], length, radix, digits, offset, evidence, upper, copy_filter;
    int8_t step;
    uint32_t copy_mask;
} SeriesRule;

struct SeriesPlanTag {
    const SeriesRule *rules;
    const uint16_t *ends;
    const uint8_t *eligible;
};

static inline int series_digit(int b) {
    if (b>='0' && b<='9') return b-'0';
    if (b>='A' && b<='F') return b-'A'+10;
    if (b>='a' && b<='f') return b-'a'+10;
    return 16;
}

typedef struct {
    uint64_t marker;
    uint32_t pos;
    int value, step;
    unsigned shape;
} SeriesSeed;

static size_t seed_slot(const SeriesSeed *table, size_t mask, uint64_t marker, unsigned shape) {
    uint64_t key = (marker ^ (shape*UINT64_C(0x9e3779b97f4a7c15)))*UINT64_C(0xd6e8feb86659fd93);
    size_t slot = (key ^ (key>>32))&mask;
    while (table[slot].shape && (table[slot].marker!=marker || table[slot].shape!=shape))
        slot=(slot+1)&mask;
    return slot;
}

/* Emit qualifying triples in stream order so tied support counts retain the
   same ordering as the Python miner. The output buffer can be retried. */
size_t series_seed_events(const uint8_t *data, size_t n, int radix, uint64_t *out, size_t capacity) {
    static const unsigned lengths[] = {2,4,5,6,8};
    size_t size=16384, used=0, count=0;
    SeriesSeed *table=calloc(size,sizeof(*table));
    if (!table) return SIZE_MAX;
    for (size_t at=0; at<n;) {
        if (series_digit(data[at])>=radix) { ++at; continue; }
        size_t start=at;
        int value=0;
        while (at<n && series_digit(data[at])<radix) {
            if (at-start<6) value=value*radix+series_digit(data[at]);
            ++at;
        }
        unsigned digits=(unsigned)(at-start);
        if (start<8 || digits>6) continue;
        uint64_t prefix=0;
        for (size_t i=start-8;i<start;++i) prefix=(prefix<<8)|data[i];
        for (unsigned i=0;i<sizeof(lengths)/sizeof(*lengths);++i) {
            unsigned width=lengths[i], shape=width*8+digits;
            uint64_t marker=prefix&(UINT64_MAX>>(64-8*width));
            if (used==size/2) {
                SeriesSeed *next=calloc(size*2,sizeof(*table));
                if (!next) { free(table); return SIZE_MAX; }
                for (size_t j=0;j<size;++j) {
                    SeriesSeed old=table[j];
                    if (old.shape) next[seed_slot(next,size*2-1,old.marker,old.shape)]=old;
                }
                free(table);
                table=next;
                size*=2;
            }
            SeriesSeed *entry=table+seed_slot(table,size-1,marker,shape);
            int step=0;
            if (entry->shape) {
                step=value-entry->value;
                if (start-entry->pos<=105 && step && step>=-16 && step<=16 && step==entry->step) {
                    if (count<capacity)
                        out[count]=((uint64_t)start<<16)|(width<<12)|(digits<<8)|(step+16);
                    ++count;
                }
            } else ++used;
            *entry=(SeriesSeed){marker,(uint32_t)start,value,step,shape};
        }
    }
    free(table);
    return count;
}

/* The current marker and typed prefix have been matched by the caller.
   Require complete preceding fields and the learned step throughout. */
static inline int series_next(const uint8_t *start,const uint8_t *field,
                              const SeriesRule *r,int copy) {
    const uint8_t *cursor=field-r->length;
    int newest=0, recent=0, previous_byte=0;
    int column=0;
    if (r->copy_filter&2) {
        column=anchor_age(field,(int)(field-start),'\n');
        if (!column) return -1;
    }
    for (int count=0;count<r->evidence;++count) {
        while (1) {
            int age=anchor_age(cursor,(int)(cursor-start),r->marker[r->length-1]);
            if (!age) return -1;
            const uint8_t *after=cursor-age+1;
            if (after-start<r->length) return -1;
            cursor=after-1;
            if (memcmp(after-r->length,r->marker,r->length)!=0) continue;
            if (field-r->length-after<=r->digits || series_digit(after[r->digits])<r->radix)
                return -1;
            if (column && column!=anchor_age(after,(int)(after-start),'\n')) return -1;
            int value=0;
            for (int j=0;j<r->digits;++j) {
                int digit=series_digit(after[j]);
                if (digit>=r->radix || (digit>=10 && ((after[j]<'a')!=r->upper))) return -1;
                value=value*r->radix+digit;
            }
            if (count && recent-value!=r->step) return -1;
            if (!count) {
                newest=value;
                previous_byte=after[r->offset];
            }
            recent=value;
            cursor=after-r->length;
            break;
        }
    }
    if ((r->copy_filter&1) && previous_byte!=copy) return -1;
    int value=newest+r->step;
    if (value<0) return -1;
    uint8_t digits[6];
    for (int j=r->digits-1;j>=0;--j) {
        int digit=value%r->radix;
        digits[j]=digit<10 ? '0'+digit : (r->upper ? 'A':'a')+digit-10;
        value/=r->radix;
    }
    if (value || memcmp(field,digits,r->offset)!=0) return -1;
    return digits[r->offset]==copy ? -1 : digits[r->offset];
}

static inline int series_proposal(const uint8_t *end,int width,int copy,const SeriesRule *r) {
    if (copy<0 || series_digit(copy)>=r->radix || r->length+r->offset>width) return -1;
    if (r->copy_mask) {
        int bit=series_digit(copy)+(copy>='a' ? 6 : 0);
        if (!(r->copy_mask&(1u<<bit))) return -1;
    }
    const uint8_t *field=end-r->offset;
    if (memcmp(field-r->length,r->marker,r->length)!=0) return -1;
    return series_next(end-width,field,r,copy);
}

/* Training scores only positions whose marker already occurs in the stream. */
void series_events(const uint8_t *data,int width,const uint32_t *positions,const int16_t *copy,
                   size_t n,const SeriesRule *r,int16_t *out) {
    for (size_t i=0;i<n;++i) {
        uint32_t p=positions[i];
        out[i]=series_proposal(data+p,width,copy[p],r);
    }
}
