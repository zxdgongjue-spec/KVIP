// Preserve the device queue, WQE bytes and this row's original Post owner.
// All variants timestamp the same instruction. Only the selected window has
// nonzero delays. No row reads or waits on another row's state.
            auto pointers = reinterpret_cast<__gm__ const uint64_t*>(
                reinterpret_cast<__gm__ uint8_t*>(ctx) + sizeof(rotating::Context));
            auto receipt = reinterpret_cast<__gm__ uint32_t*>(pointers[3]) + (b * 4 + epoch) * 16;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(receipt), 64);
            const uint32_t delay = receipt[14];
            const uint64_t ready = GetSystemCycle();
            uint64_t issuing = GetSystemCycle();
            while (issuing - ready < delay) issuing = GetSystemCycle();
            st_dev(uint32_t(head),reinterpret_cast<__gm__ uint32_t*>(db),0);
            const uint64_t issued = GetSystemCycle();
            auto stamps = reinterpret_cast<__gm__ uint64_t*>(receipt);
            stamps[1] = ready;
            stamps[2] = issuing;
            stamps[3] = issued;
            receipt[1] = 0x57504834U;
            receipt[8] = input.GetValue(64);
            receipt[9] = GetBlockIdx();
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(receipt), 64);
