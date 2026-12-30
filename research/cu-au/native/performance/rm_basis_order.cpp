// Supplemental bridge for the same pinned PhreeqcRM ABI as rm_cell_checkpoint.
// Only restore the order of existing secondary masters within an MB unknown.
// The master chosen by PHREEQC (slot zero) can never be changed by this API.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "PhreeqcRM.h"
#include "IPhreeqcPhast.h"
#include "Phreeqc.h"
#include <algorithm>

namespace {
struct Secondary : Phreeqc {
    static int swap(Phreeqc& p, size_t i, size_t a, size_t b) {
        if (!a || !b || i >= p.*(&Secondary::count_unknowns)) return -1;
        auto* u = (p.*(&Secondary::x)).at(i);
        if (!u || u->type != MB || a >= u->master.size() || b >= u->master.size()) return -2;
        if (!u->master[a] || !u->master[b] ||
            u->master[a]->in != REWRITE || u->master[b]->in != REWRITE) return -3;
        std::swap(u->master[a],u->master[b]);
        return 0;
    }
};
}

extern "C" __declspec(dllexport) int pyneral_secondary_swap(int id, size_t row,
                                                            size_t a, size_t b) noexcept {
    try {
        using Lookup = PhreeqcRM* (*)(int);
        HMODULE dll = GetModuleHandleW(L"PhreeqcRM.dll");
        if (!dll) return -4;
        const auto lookup = reinterpret_cast<Lookup>(GetProcAddress(dll,
            "?GetInstance@?$StaticIndexer@VPhreeqcRM@@@@SAPEAVPhreeqcRM@@H@Z"));
        auto* rm = lookup ? lookup(id) : nullptr;
        if (!rm || rm->GetThreadCount()!=1) return -5;
        auto* worker = static_cast<IPhreeqcPhast*>(rm->GetIPhreeqcPointer(0));
        if (!worker || !worker->Get_PhreeqcPtr()) return -6;
        return Secondary::swap(*worker->Get_PhreeqcPtr(),row,a,b);
    } catch (...) { return -7; }
}
