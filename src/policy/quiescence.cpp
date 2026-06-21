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
     // 如果目的地有對方棋子，就代表這步是 capture
}

// 給走法一個排序分數，讓比較有價值的步先搜
static int move_score(State *state, const Move& mv){
    int opp = 1 - state->player;

    // 目的地被吃掉的棋子
    int captured = state->piece_at(
        opp,
        (int)mv.second.first,
        (int)mv.second.second
    );

    // 移動的棋子
    int mover = state->piece_at(
        state->player,
        (int)mv.first.first,
        (int)mv.first.second
    );

    static const int value[7] = {
        0, 20, 60, 70, 80, 200, 100000
    };

    int score = 0;

    // MVV-LVA 概念：
    // 優先吃價值高的棋子，但用價值低的棋去吃會更好
    if(captured){
        score += value[captured] * 10 - value[mover];
    }

    // 如果士兵走到底線，給額外獎勵
    if(mover == 1){
        int to_r = (int)mv.second.first;
        if(to_r == 0 || to_r == BOARD_H - 1){
            score += 300;
        }
    }

    return score;
}

// 比原本 evaluate 多加一些局面特徵
static int better_eval(
    State *state,
    const QSParams& p,
    GameHistory& history
){
    // 使用 state 原本的 evaluate
    int score = state->evaluate(
        p.use_kp_eval,
        p.use_eval_mobility,
        &history
    );

    // 如果還沒有產生合法步，就先產生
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

// Quiescence Search：
// 當一般搜尋到葉節點時，不直接 evaluate，
// 而是繼續搜尋「吃子步」，避免剛好停在激烈交換中的局面。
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

    // 更新目前搜尋到的最深 ply
    if(ply > ctx.seldepth){
        ctx.seldepth = ply;
    }

    if(ctx.stop){
        return 0;
    }

    if(state->legal_actions.empty() && state->game_state == UNKNOWN){
        state->get_legal_actions();
    }

    // 終局判斷
    if(state->game_state == WIN){
        return P_MAX - ply;
    }

    if(state->game_state == DRAW){
        return 0;
    }

    // 重複局面判斷
    int rep_score;
    if(state->check_repetition(history, rep_score)){
        return rep_score;
    }

    history.push(state->hash());

    // stand_pat：不繼續吃子時，這個局面的靜態評估
    int stand_pat = better_eval(
        state,
        p,
        history
    );

    // 如果已經達到 quiescence depth，或分數已經大於 beta，直接剪枝
    if(depth <= 0 || stand_pat >= beta){
        history.pop(state->hash());
        return stand_pat;
    }

    // alpha 至少要保留目前靜態評估
    if(stand_pat > alpha){
        alpha = stand_pat;
    }

    // 複製合法步，並依照 move_score 排序
    std::vector<Move> actions = state->legal_actions;

    std::sort(actions.begin(), actions.end(),
        [state](const Move& a, const Move& b){
            return move_score(state, a) > move_score(state, b);
        }
    );

    // quiescence 只延伸吃子步
    for(auto& action : actions){
        if(!is_capture(state, action)){
            continue;
        }

        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();

        // negamax 形式搜尋子節點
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

        // 如果換手，要把分數取負
        int score = same ? raw : -raw;

        delete next;

        // beta cutoff：對手不會讓我們走到這麼好的局面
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
