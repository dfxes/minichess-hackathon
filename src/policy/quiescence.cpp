#include <utility>
#include <algorithm>
#include "state.hpp"
#include "quiescence.hpp"

static bool is_capture(State *state, const Move& action){
    int opp = 1 - state->player;
    return state->piece_at(
        opp,
        (int)action.second.first,
        (int)action.second.second
    ) != 0;
}

static int move_score(State *state, const Move& mv){
    int opp = 1 - state->player;

    int captured = state->piece_at(
        opp,
        (int)mv.second.first,
        (int)mv.second.second
    );

    int mover = state->piece_at(
        state->player,
        (int)mv.first.first,
        (int)mv.first.second
    );

    static const int value[7] = {
        0, 20, 60, 70, 80, 200, 100000
    };

    int score = 0;

    if(captured){
        score += value[captured] * 10 - value[mover];
    }

    if(mover == 1){
        int to_r = (int)mv.second.first;
        if(to_r == 0 || to_r == BOARD_H - 1){
            score += 300;
        }
    }

    return score;
}

static int better_eval(
    State *state,
    const QSParams& p,
    GameHistory& history
){
    int score = state->evaluate(
        p.use_kp_eval,
        p.use_eval_mobility,
        &history
    );

    if(state->legal_actions.empty() &&
       state->game_state == UNKNOWN){
        state->get_legal_actions();
    }

    // 額外鼓勵主動局面
    score += (int)state->legal_actions.size();

    // 找自己的王和對方的王
    int self_kr = -1, self_kc = -1;
    int opp_kr = -1, opp_kc = -1;

    auto self_board = state->board.board[state->player];
    auto opp_board  = state->board.board[1 - state->player];

    for(int r=0;r<BOARD_H;r++){
        for(int c=0;c<BOARD_W;c++){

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

    // King pressure
    if(self_kr != -1 && opp_kr != -1){

        int dist =
            std::max(
                std::abs(self_kr - opp_kr),
                std::abs(self_kc - opp_kc)
            );

        score += (10 - dist);
    }

    return score;
}

int Quiescence::qsearch(
    State *state,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const QSParams& p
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

    int stand_pat = better_eval(
        state,
        p,
        history
    );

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
        if(!is_capture(state, action)){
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

int Quiescence::eval_ctx(
    State *state,
    int depth,
    int alpha,
    int beta,
    GameHistory& history,
    int ply,
    SearchContext& ctx,
    const QSParams& p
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
        history.pop(state->hash());

        int score = qsearch(
            state,
            p.quiescence_depth,
            alpha,
            beta,
            history,
            ply,
            ctx,
            p
        );

        return score;
    }

    int best_score = M_MAX;

    std::vector<Move> actions = state->legal_actions;

    std::sort(actions.begin(), actions.end(),
        [state](const Move& a, const Move& b){
            return move_score(state, a) > move_score(state, b);
        }
    );

    for(auto& action : actions){

        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        int raw = eval_ctx(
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

SearchResult Quiescence::search(
    State *state,
    int depth,
    GameHistory& history,
    SearchContext& ctx
){
    ctx.reset();

    QSParams p = QSParams::from_map(ctx.params);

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

    for(auto& action : actions){
        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        int raw = eval_ctx(
            next,
            depth - 1,
            -beta,
            -alpha,
            history,
            1,
            ctx,
            p
        );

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

ParamMap Quiescence::default_params(){
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial", "true"},
        {"QuiescenceDepth", "2"},
    };
}

std::vector<ParamDef> Quiescence::param_defs(){
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
        {"QuiescenceDepth", ParamDef::SPIN, "2", 0, 12},
    };
}
