// Additional equilibrium workspace of the exact PHREEQC build. Access through
// typed pointers to members. No pointers or memory layouts cross a checkpoint.
struct Workspace : Phreeqc {
    static std::string basis(Phreeqc& p) {
        std::string result;
        const auto& eqs = p.*(&Workspace::x);
        for (size_t i=0; i < p.*(&Workspace::count_unknowns); ++i) {
            auto* v = eqs.at(i);
            result += std::to_string(v->type) + ":";
            for (const auto* m : v->master) {
                result += std::string(m->elt->name) + ",";
            }
            if (v->type == PP && v->phase) result += std::string(v->phase->name);
            result += ";";
        }
        return result;
    }
};
