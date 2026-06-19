#include <utility>
#include <algorithm>
#include "state.hpp"
#include "pvs.hpp"

static int move_score(State *state, const Move& mv){
    int opp = 1 - state->player;

    int captured = state->piece_at(
        opp,
        (int)mv.second.first,
        (int)mv.second.second
    );

    static const int value[7] = {
        0,
        20,
        60,
        70,
        80,
        200,
        100000
    };

    return value[captured];
}

int PVS::eval_ctx(
    State *state,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const PVSParams& p
){
    ctx.nodes++;

    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }
    if(ctx.stop){
        return 0;
    }

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }
    if(state->game_state == WIN){
        return P_MAX - ply;
    }
    if(state->game_state == DRAW){
        return 0;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }
    history.push(state->hash());

    if(depth <= 0){
        int score = state->evaluate(
            p.use_kp_eval,
            p.use_eval_mobility,
            &history
        );
        history.pop(state->hash());
        return score;
    }

    int best_score = M_MAX;
    bool first_child = true;

    std::vector<Move> actions = state->legal_actions;

    std::sort(actions.begin(), actions.end(),
        [state](const Move& a, const Move& b){
            return move_score(state, a) > move_score(state, b);
        }
    );

    for(auto& action : actions){
        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();
        int raw;

        if(first_child){
            raw = eval_ctx(next, depth - 1, -beta, -alpha, history, ply + 1, ctx, p);
            first_child = false;
        }else{
            raw = eval_ctx(next, depth - 1, -alpha - 1, -alpha, history, ply + 1, ctx, p);
            int score_probe = same ? raw : -raw;
            if(score_probe > alpha && score_probe < beta){
                raw = eval_ctx(next, depth - 1, -beta, -alpha, history, ply + 1, ctx, p);
            }
        }

        int score = same ? raw : -raw;
        delete next;

        if(score > best_score){
            best_score = score;
        }
        if(best_score > alpha){
            alpha = best_score;
        }
        if(alpha >= beta){
            break;
        }
    }

    history.pop(state->hash());
    return best_score;
}

SearchResult PVS::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    ctx.reset();
    PVSParams p = PVSParams::from_map(ctx.params);
    SearchResult result;
    result.depth = depth;

    if(!state->legal_actions.size()){
        state->get_legal_actions();
    }

    if(!state->legal_actions.empty()){
        result.best_move = state->legal_actions[0];
        result.pv = {result.best_move};
    }

    int best_score = M_MAX;
    int alpha = M_MAX;
    int beta = P_MAX;

    std::vector<Move> actions = state->legal_actions;

    std::sort(actions.begin(), actions.end(),
        [state](const Move& a, const Move& b){
            return move_score(state, a) > move_score(state, b);
        }
    );

    int move_index = 0;
    int total_moves = (int)actions.size();
    bool first_child = true;

    for(auto& action : actions){

        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();
        int raw;

        if(first_child){
            raw = eval_ctx(next, depth - 1, -beta, -alpha, history, 1, ctx, p);
            first_child = false;
        }else{
            raw = eval_ctx(next, depth - 1, -alpha - 1, -alpha, history, 1, ctx, p);
            int score_probe = same ? raw : -raw;
            if(score_probe > alpha && score_probe < beta){
                raw = eval_ctx(next, depth - 1, -beta, -alpha, history, 1, ctx, p);
            }
        }

        int score = same ? raw : -raw;
        delete next;

        if(score > best_score){
            best_score = score;
            result.best_move = action;
            result.pv = {result.best_move};
            if(p.report_partial && ctx.on_root_update){
                ctx.on_root_update({
                    result.best_move,
                    best_score,
                    depth,
                    move_index + 1,
                    total_moves
                });
            }
        }
        if(best_score > alpha){
            alpha = best_score;
        }
        move_index++;
    }

    result.score = best_score;
    result.seldepth = ctx.seldepth;
    result.nodes = ctx.nodes;
    if(result.pv.empty() && !state->legal_actions.empty()){
        result.pv = {result.best_move};
    }
    return result;
}

ParamMap PVS::default_params(){
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial", "true"},
    };
}

std::vector<ParamDef> PVS::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
    };
}
