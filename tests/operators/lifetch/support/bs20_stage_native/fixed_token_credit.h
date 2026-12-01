// SPDX-License-Identifier: Apache-2.0
// Included inside fixed_post once PrivatePort and the row receipt layout are defined.
#pragma once
struct PrivateTokenCredit {
    uint32_t pending{}, peak{}, solo{}, deferred{}, sent{}, returned{}, largest{}, posts{}, receipts{};
    bool stopped{};

    __aicore__ inline uint32_t Tokens(const joint_tail::Saved& s, uint32_t batch) {
        return s.ends[batch] - (batch ? s.ends[batch-1] : 0U);
    }
    __aicore__ inline void Advance(joint_tail::Saved& s, PrivatePort& p, uint32_t bit) {
        const uint32_t seen = s.seen;
        joint_tail::PollOne(s,p);
        if (s.seen != seen) {
            // A real CQE (successful or failed) acknowledged exactly one posted batch.
            const uint32_t tokens = Tokens(s,seen);
            pending -= tokens;
            returned += tokens;
            ++receipts;
        }
        // A timeout, stale ownership, or pre-existing poisoned SQ can strand a
        // completion. Its tokens remain charged. Stop all new admissions on this
        // owner; still poll already posted work on other private queues.
        if (s.stop && s.issued != s.seen) stopped = true;
        if (s.stop || s.error || s.issued == s.count || s.issued != s.seen) return;
        if (stopped) {
            s.error = p.Invalid();
            s.stop = true;
            return;
        }
        const uint32_t batch = Tokens(s,s.issued);
        if (pending && (batch > KVIP_FIXED_PRIVATE_TOKEN_CAP ||
                        pending > KVIP_FIXED_PRIVATE_TOKEN_CAP - batch)) {
            deferred |= bit;
            return;
        }
        if (!joint_tail::PostOne(s,p)) return;
        if (p.Producer() != s.sqHead+s.ends[s.issued-1]) {
            // The device did not confirm a new SQ head. Further posts would
            // make ownership ambiguous. Report the error on the original Q.
            s.stop = stopped = true;
            s.error = p.Invalid();
            return;
        }
        pending += batch;
        sent += batch;
        ++posts;
        if (batch > KVIP_FIXED_PRIVATE_TOKEN_CAP) ++solo;
        if (batch > largest) largest = batch;
        if (pending > peak) peak = pending;
    }
    __aicore__ inline void Publish(__gm__ Binding* r, uint32_t agent) {
        auto base = reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
        auto line = base + kLineWords*(kRowCompletionBase+kRows+agent);
        line[0]=1; line[1]=agent+1; line[2]=KVIP_FIXED_PRIVATE_TOKEN_CAP;
        line[3]=peak; line[4]=solo; line[5]=deferred;
        line[6]=sent; line[7]=returned; line[8]=pending; line[9]=stopped;
        line[10]=largest; line[11]=posts; line[12]=receipts;
        FlushLine(line);
    }
};
