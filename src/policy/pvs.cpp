#include <utility>
#include <algorithm>
#include <cstdlib>
#include "state.hpp"
#include "pvs.hpp"

static bool is_noisy(State *state, const Move& action){
    int opp = 1 - state->player;

    if(state->piece_at(
        opp,
        (int)action.second.first,
        (int)action.second.second
    ) != 0){
        return true;
    }

    int mover = state->piece_at(
        state->player,
        (int)action.first.first,
        (int)action.first.second
    );

    if(mover == 1){
        int to_r = (int)(action.second.first % BOARD_H);
        return to_r == 0 || to_r == BOARD_H - 1;
    }

    return false;
}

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

static int pvs_static_eval(
    State *state,
    const PVSParams& p,
    GameHistory& history
){
    int score = state->evaluate(
        p.use_kp_eval,
        p.use_eval_mobility,
        &history
    );

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }

    score += (int)state->legal_actions.size();

    int self_kr = -1, self_kc = -1;
    int opp_kr = -1, opp_kc = -1;

    auto self_board = state->board.board[state->player];
    auto opp_board = state->board.board[1 - state->player];

    for(int r = 0; r < BOARD_H; r++){
        for(int c = 0; c < BOARD_W; c++){
            if(self_board[r][c] == 6){
                self_kr = r;
                self_kc = c;
            }
            if(opp_board[r][c] == 6){
                opp_kr = r;
                opp_kc = c;
            }
        }
    }

    if(self_kr != -1 && opp_kr != -1){
        int dist = std::max(
            std::abs(self_kr - opp_kr),
            std::abs(self_kc - opp_kc)
        );
        score += 10 - dist;
    }

    return score;
}

static int qsearch(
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
        return -p.draw_contempt;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score == 0 ? -p.draw_contempt : rep_score;
    }

    history.push(state->hash());

    int stand_pat = pvs_static_eval(state, p, history);
    if(depth <= 0 || stand_pat >= beta){
        history.pop(state->hash());
        return stand_pat;
    }
    if(stand_pat > alpha){
        alpha = stand_pat;
    }

    std::vector<Move> actions = state->legal_actions;
    std::sort(actions.begin(), actions.end(),
        [state](const Move& a, const Move& b){
            return move_score(state, a) > move_score(state, b);
        }
    );

    for(auto& action : actions){
        if(!is_noisy(state, action)){
            continue;
        }

        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        int raw = qsearch(
            next,
            depth - 1,
            -beta,
            -alpha,
            history,
            ply + 1,
            ctx,
            p
        );

        int score = same ? raw : -raw;
        delete next;

        if(score >= beta){
            history.pop(state->hash());
            return score;
        }
        if(score > alpha){
            alpha = score;
        }
    }

    history.pop(state->hash());
    return alpha;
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
        return -p.draw_contempt;
    }

    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score == 0 ? -p.draw_contempt : rep_score;
    }
    history.push(state->hash());

    if(depth <= 0){
        history.pop(state->hash());
        return qsearch(
            state,
            p.quiescence_depth,
            alpha,
            beta,
            history,
            ply,
            ctx,
            p
        );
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
        {"QuiescenceDepth", "2"},
        {"DrawContempt", "30"},
    };
}

std::vector<ParamDef> PVS::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
        {"QuiescenceDepth", ParamDef::SPIN, "2", 0, 12},
        {"DrawContempt", ParamDef::SPIN, "30", -500, 500},
    };
}
