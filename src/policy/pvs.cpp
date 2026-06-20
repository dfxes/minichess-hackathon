#include <utility>
#include <algorithm>
#include <cstdlib>
#include <array>
#include <unordered_map>
#include "state.hpp"
#include "pvs.hpp"

namespace {
/* 置換表節點的分數種類：
 * - EXACT：這個分數就是該局面的精確搜尋值
 * - LOWER：實際分數至少有這麼高，通常來自 alpha/beta 截斷
 * - UPPER：實際分數最多只有這麼高，代表搜尋時沒有超過 alpha
 */
enum TTFlag { TT_EXACT, TT_LOWER, TT_UPPER };

struct TTEntry {
    int depth;
    int score;
    TTFlag flag;
    Move best_move;
    bool has_move;
};

thread_local std::unordered_map<uint64_t, TTEntry> tt;
thread_local std::array<std::array<Move, 2>, 128> killers{};

static bool same_move(const Move& a, const Move& b){
    return a.first == b.first && a.second == b.second;
}

static bool is_king_capture(State *state, const Move& action){
    return state->piece_at(
        1 - state->player,
        (int)action.second.first,
        (int)action.second.second
    ) == 6;
}

static int child_alpha(int alpha, int beta, bool same){
    return same ? alpha : -beta;
}

static int child_beta(int alpha, int beta, bool same){
    return same ? beta : -alpha;
}

static int child_null_alpha(int alpha, bool same){
    return same ? alpha : -alpha - 1;
}

static int child_null_beta(int alpha, bool same){
    return same ? alpha + 1 : -alpha;
}
}

/* noisy move 代表會立刻改變戰術局面的走法。
 * Quiescence search 只延伸吃子和升變，避免剛好停在吃子交換的中間，
 * 導致評估值看起來太樂觀或太悲觀。
 */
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

/* 走法排序用的啟發式分數。
 * 吃子採用類似 MVV-LVA 的概念：吃到越貴的棋越優先，
 * 兵升變會加分，吃王則自然會排在最前面。
 */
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

    int score = value[captured] * 10;

    int mover = state->piece_at(
        state->player,
        (int)mv.first.first,
        (int)mv.first.second
    );
    if(captured){
        score -= value[mover];
    }

    if(mover == 1){
        int to_r = (int)(mv.second.first % BOARD_H);
        if(to_r == 0 || to_r == BOARD_H - 1){
            score += 3000;
        }
    }

    return score;
}

/* 綜合戰術排序和 killer move 的排序分數。
 * killer move 是之前在同一層造成 beta cutoff 的安靜步，
 * 提早搜尋它通常可以更快剪枝。
 */
static int ordered_score(State *state, const Move& mv, int ply){
    int score = move_score(state, mv);

    if(ply >= 0 && ply < (int)killers.size()){
        if(same_move(mv, killers[ply][0])){
            score += 900000;
        }else if(same_move(mv, killers[ply][1])){
            score += 800000;
        }
    }

    return score;
}

/* 每一層最多記兩個 killer move。 */
static void remember_killer(const Move& mv, int ply){
    if(ply < 0 || ply >= (int)killers.size()){
        return;
    }
    if(same_move(mv, killers[ply][0])){
        return;
    }
    killers[ply][1] = killers[ply][0];
    killers[ply][0] = mv;
}

/* qsearch 使用的靜態評估。
 * 先呼叫 State::evaluate()，再補一點行動力和靠近敵王的壓力分數，
 * 讓戰術延伸後的葉節點比較更細緻。
 */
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

/* Quiescence search。
 * 一般搜尋到 depth 0 後，只繼續搜尋吃子和升變。
 * 這可以降低 horizon effect，避免引擎在明顯的回吃或升變前就停止評估。
 */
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
    /* stand-pat 表示「不走任何戰術步」的目前評估。
     * 如果這個分數已經超過 beta，對手不會讓這條分支發生，可以直接剪枝。
     */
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

/* Principal Variation Search。
 * 第一個子節點用完整 alpha-beta window 搜尋，假設它是主變例。
 * 其他子節點先用很窄的 null window 試探；只有看起來可能變好的走法，
 * 才重新用完整 window 搜尋。排序夠好時，PVS 會比普通 alpha-beta 更快。
 */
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

    uint64_t key = state->hash();
    auto it = tt.find(key);
    int original_alpha = alpha;
    int original_beta = beta;
    /* 如果置換表裡有同局面，而且搜尋深度足夠，就直接重用結果。 */
    if(it != tt.end() && it->second.depth >= depth){
        const TTEntry& entry = it->second;
        if(entry.flag == TT_EXACT){
            return entry.score;
        }
        if(entry.flag == TT_LOWER){
            alpha = std::max(alpha, entry.score);
        }else if(entry.flag == TT_UPPER){
            beta = std::min(beta, entry.score);
        }
        if(alpha >= beta){
            return entry.score;
        }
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
    Move best_move;
    bool has_best_move = false;
    bool first_child = true;

    std::vector<Move> actions = state->legal_actions;
    Move tt_move;
    bool has_tt_move = false;
    if(it != tt.end() && it->second.has_move){
        tt_move = it->second.best_move;
        has_tt_move = true;
    }

    std::sort(actions.begin(), actions.end(),
        [state, ply, has_tt_move, tt_move](const Move& a, const Move& b){
            int as = ordered_score(state, a, ply);
            int bs = ordered_score(state, b, ply);
            if(has_tt_move){
                if(same_move(a, tt_move)){
                    as += 1000000;
                }
                if(same_move(b, tt_move)){
                    bs += 1000000;
                }
            }
            return as > bs;
        }
    );

    for(auto& action : actions){
        State* next = state->next_state(action);
        bool same = next->same_player_as_parent();
        int raw;

        if(first_child){
            /* 第一個走法當成主變例候選，用完整 window 搜尋。 */
            raw = eval_ctx(
                next,
                depth - 1,
                child_alpha(alpha, beta, same),
                child_beta(alpha, beta, same),
                history,
                ply + 1,
                ctx,
                p
            );
            first_child = false;
        }else{
            /* null-window 試探：通常足以證明這步不會比目前最佳步好。 */
            raw = eval_ctx(
                next,
                depth - 1,
                child_null_alpha(alpha, same),
                child_null_beta(alpha, same),
                history,
                ply + 1,
                ctx,
                p
            );
            int score_probe = same ? raw : -raw;
            if(score_probe > alpha && score_probe < beta){
                /* 如果試探結果可能提高 alpha，就用完整 window 重新確認。 */
                raw = eval_ctx(
                    next,
                    depth - 1,
                    child_alpha(alpha, beta, same),
                    child_beta(alpha, beta, same),
                    history,
                    ply + 1,
                    ctx,
                    p
                );
            }
        }

        int score = same ? raw : -raw;
        delete next;

        if(score > best_score){
            best_score = score;
            best_move = action;
            has_best_move = true;
        }
        if(best_score > alpha){
            alpha = best_score;
        }
        if(alpha >= beta){
            if(!is_noisy(state, action)){
                remember_killer(action, ply);
            }
            break;
        }
    }

    history.pop(state->hash());
    /* 把結果存進置換表，之後遇到相同局面可以省掉重複搜尋。 */
    TTFlag flag = TT_EXACT;
    if(best_score <= original_alpha){
        flag = TT_UPPER;
    }else if(best_score >= original_beta){
        flag = TT_LOWER;
    }
    tt[key] = {depth, best_score, flag, best_move, has_best_move};
    return best_score;
}

/* Root search。
 * 這裡負責選出真正要下的那一步。
 * 也會先保留一個合法步當 fallback，避免 timeout 或 stop 時輸出非法步。
 */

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

    if(depth <= 1){
        /* 每次 go command 的 iterative deepening 都會從 depth 1 開始。
         * 這裡順便控制置換表大小，並重置這輪搜尋的 killer moves。
         */
        if(tt.size() > 200000){
            tt.clear();
        }
        for(auto& row : killers){
            row[0] = Move();
            row[1] = Move();
        }
    }

    if(!state->legal_actions.size()){
        state->get_legal_actions();
    }

    if(state->game_state == WIN){
        for(auto& action : state->legal_actions){
            if(is_king_capture(state, action)){
                result.best_move = action;
                result.pv = {result.best_move};
                result.score = P_MAX;
                result.seldepth = ctx.seldepth;
                result.nodes = ctx.nodes;
                return result;
            }
        }
    }

    if(!state->legal_actions.empty()){
        /* 合法步 fallback。
         * 如果時間到之前還沒找到更好的步，UBGI 仍然可以輸出這個合法步。
         */
        result.best_move = state->legal_actions[0];
        result.pv = {result.best_move};
    }

    int best_score = M_MAX;
    int alpha = M_MAX;
    int beta = P_MAX;

    std::vector<Move> actions = state->legal_actions;
    uint64_t root_key = state->hash();
    Move tt_move;
    bool has_tt_move = false;
    auto root_it = tt.find(root_key);
    if(root_it != tt.end() && root_it->second.has_move){
        tt_move = root_it->second.best_move;
        has_tt_move = true;
    }

    std::sort(actions.begin(), actions.end(),
        [state, has_tt_move, tt_move](const Move& a, const Move& b){
            int as = ordered_score(state, a, 0);
            int bs = ordered_score(state, b, 0);
            if(has_tt_move){
                if(same_move(a, tt_move)){
                    as += 1000000;
                }
                if(same_move(b, tt_move)){
                    bs += 1000000;
                }
            }
            return as > bs;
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
            raw = eval_ctx(
                next,
                depth - 1,
                child_alpha(alpha, beta, same),
                child_beta(alpha, beta, same),
                history,
                1,
                ctx,
                p
            );
            first_child = false;
        }else{
            raw = eval_ctx(
                next,
                depth - 1,
                child_null_alpha(alpha, same),
                child_null_beta(alpha, same),
                history,
                1,
                ctx,
                p
            );
            int score_probe = same ? raw : -raw;
            if(score_probe > alpha && score_probe < beta){
                raw = eval_ctx(
                    next,
                    depth - 1,
                    child_alpha(alpha, beta, same),
                    child_beta(alpha, beta, same),
                    history,
                    1,
                    ctx,
                    p
                );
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
    if(!state->legal_actions.empty()){
        tt[root_key] = {depth, best_score, TT_EXACT, result.best_move, true};
    }
    return result;
}

/* PVS 預設參數。
 * DrawContempt 會讓重複/和棋稍微扣分，鼓勵引擎在限時搜尋中繼續找勝機。
 */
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
