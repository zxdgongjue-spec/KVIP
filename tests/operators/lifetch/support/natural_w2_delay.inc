            // The caller has already skipped empty rows and published the SQ entries.
            // Preserve each row's Post owner and ring the original doorbell once.
            if (rt_batch == 32 && epoch == 1 && (b & 3U) != 0) {
                const uint64_t delayTicks = uint64_t(b & 3U) * W2_STEP_TICKS;
                const uint64_t startTick = GetSystemCycle();
                while (GetSystemCycle() - startTick < delayTicks) {}
            }
