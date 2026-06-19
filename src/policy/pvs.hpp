#pragma once
#include "search_types.hpp"
#include "game_history.hpp"

struct PVSParams {
    bool use_kp_eval = true;
    bool use_eval_mobility = true;
    bool report_partial = true;
    int quiescence_depth = 2;
    int draw_contempt = 30;

    static PVSParams from_map(const ParamMap& m){
        PVSParams p;
        p.use_kp_eval       = param_bool(m, "UseKPEval", true);
        p.use_eval_mobility = param_bool(m, "UseEvalMobility", true);
        p.report_partial    = param_bool(m, "ReportPartial", true);
        p.quiescence_depth  = param_int(m, "QuiescenceDepth", 2);
        p.draw_contempt     = param_int(m, "DrawContempt", 30);
        return p;
    }
};

class PVS{
public:
    static int eval_ctx(
        State *state,
        int depth,
        int alpha,
        int beta,
        GameHistory& history,
        int ply,
        SearchContext& ctx,
        const PVSParams& p
    );

    static SearchResult search(
        State *state,
        int depth,
        GameHistory& history,
        SearchContext& ctx
    );

    static ParamMap default_params();
    static std::vector<ParamDef> param_defs();
};
