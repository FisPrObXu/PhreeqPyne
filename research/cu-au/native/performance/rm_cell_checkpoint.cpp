// Project-owned ABI bridge for the pinned serial Windows PhreeqcRM 3.8.6 build.
// Each Stage 10 domain owns one worker. Its next persistent command replaces
// EQUILIBRIUM_PHASES, modifies solution 1 and runs cell 1. Only a quiescent
// worker is eligible. Never copy object memory, pointers or PHREEQC ownership.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "PhreeqcRM.h"
#include <cstdio>
#include "IPhreeqcPhast.h"
#include "Phreeqc.h"
#include "Solution.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<unsigned char>;
using Named = std::map<std::string, double>;
using Indexed = std::map<int, double>;
static_assert(sizeof(double) == 8 && sizeof(int) == 4, "Windows x64 ABI required");
constexpr unsigned magic = 0x364d5250;
constexpr size_t max_bytes = 1024 * 1024;

Phreeqc& handle(int id) {
    // RM_Create owns ordinary PhreeqcRM objects. Resolve its exported template
    // specialization in the pinned DLL, not a separate local template registry.
    using Lookup = PhreeqcRM* (*)(int);
    HMODULE dll = GetModuleHandleW(L"PhreeqcRM.dll");
    if (!dll) throw std::runtime_error("missing RM");
    const auto lookup = reinterpret_cast<Lookup>(GetProcAddress(dll,
        "?GetInstance@?$StaticIndexer@VPhreeqcRM@@@@SAPEAVPhreeqcRM@@H@Z"));
    if (!lookup) throw std::runtime_error("incompatible RM ABI");
    auto* rm = lookup(id);
    if (!rm || rm->GetThreadCount() != 1) throw std::runtime_error("bad RM worker");
    auto* worker = static_cast<IPhreeqcPhast*>(rm->GetIPhreeqcPointer(0));
    if (!worker || !worker->Get_PhreeqcPtr()) throw std::runtime_error("missing worker");
    return *worker->Get_PhreeqcPtr();
}

#include "rm_cell_workspace.hpp"

extern "C" __declspec(dllexport) int pyneral_basis(int id, char* dest, size_t size) noexcept {
    try {
        const auto text = Workspace::basis(handle(id));
        if (!dest || size <= text.size()) return -2;
        std::memcpy(dest, text.c_str(), text.size()+1);
        return static_cast<int>(text.size());
    } catch (...) { return -1; }
}

cxxSolution& solution(int id) {
    auto& s = handle(id).Get_Rxn_solution_map().at(1);
    if (s.Get_new_def()) throw std::runtime_error("new definition");
    if (!s.Get_isotopes().empty()) throw std::runtime_error("isotopes");
    if (s.Get_initial_data()) throw std::runtime_error("initial data");
    return s;
}

struct Save {
    Bytes bytes;
    template<class T> void put(T v) {
        auto p = reinterpret_cast<const unsigned char*>(&v);
        bytes.insert(bytes.end(), p, p+sizeof(T));
    }
    void put(const std::string& key) {
        put(static_cast<unsigned>(key.size()));
        bytes.insert(bytes.end(), key.begin(), key.end());
    }
    template<class Map> void values(const Map& m) {
        put(static_cast<unsigned>(m.size()));
        for (const auto& entry : m) {
            put(entry.first);
            put(entry.second);
        }
    }
};

struct Read {
    const unsigned char* p;
    size_t left;
    template<class T> T get() {
        if (left < sizeof(T)) throw std::runtime_error("truncated cell");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        left -= sizeof(T);
        return v;
    }
    double number() {
        double v = get<double>();
        if (!std::isfinite(v)) throw std::runtime_error("invalid value");
        return v;
    }
    void key(int& v) { v = get<int>(); }
    void key(std::string& v) {
        auto n = get<unsigned>();
        if (n == 0 || n > left || n > 1024) throw std::runtime_error("bad key");
        v.assign(reinterpret_cast<const char*>(p), n);
        left -= n;
        p += n;
    }
    template<class Map> void values(Map& m) {
        auto n = get<unsigned>();
        if (n > 65536) throw std::runtime_error("bad count");
        while (n--) {
            typename Map::key_type k;
            key(k);
            if (!m.emplace(k,number()).second) throw std::runtime_error("duplicate");
        }
    }
};

#define CELL_SCALARS(F) F(patm) F(potV) F(tc) F(ph) F(pe) F(mu) F(ah2o) F(total_h) \
    F(total_o) F(cb) F(mass_water) F(density) F(viscosity) F(viscos_0) F(soln_vol) F(total_alkalinity)
#define CELL_MAPS(F) F(Named,totals) F(Named,master_activity) F(Named,species_gamma) \
    F(Indexed,species_map) F(Indexed,log_gamma_map) F(Indexed,log_molalities_map)
}

extern "C" __declspec(dllexport) int pyneral_save_cell(int id, unsigned char* dest, size_t size) noexcept {
    try {
        auto& s = solution(id);
        Save out;
        out.put(magic);
#define SCALAR(k) out.put(s.Get_##k());
#define TABLE(t,k) out.values(static_cast<const t&>(s.Get_##k()));
        CELL_SCALARS(SCALAR)
        CELL_MAPS(TABLE)
#undef SCALAR
#undef TABLE
        if (!dest || out.bytes.size() > size || out.bytes.size() > max_bytes) return -2;
        std::memcpy(dest, out.bytes.data(), out.bytes.size());
        return static_cast<int>(out.bytes.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "checkpoint read: %s\n", e.what());
        return -1;
    } catch (...) { return -1; }
}

extern "C" __declspec(dllexport) int pyneral_load_cell(int id, const unsigned char* data, size_t size) noexcept {
    try {
        if (!data || size > max_bytes) return -2;
        Read in{data,size};
        if (in.get<unsigned>() != magic) return -3;
#define SCALAR(k) const auto k = in.number();
#define TABLE(t,k) t k; in.values(k);
        CELL_SCALARS(SCALAR)
        CELL_MAPS(TABLE)
#undef SCALAR
#undef TABLE
        if (in.left || mass_water <= 0 || totals.empty()) return -4;
        auto& s = solution(id);
#define SCALAR(k) s.Set_##k(k);
#define TABLE(t,k) static_cast<t&>(s.Get_##k()).swap(k);
        CELL_SCALARS(SCALAR)
        CELL_MAPS(TABLE)
#undef SCALAR
#undef TABLE
        return 0;
    } catch (...) { return -1; }
}
