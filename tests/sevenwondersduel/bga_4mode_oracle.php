<?php
declare(strict_types=1);

error_reporting(E_ALL & ~E_DEPRECATED & ~E_USER_DEPRECATED);
ini_set('display_errors', '0');

$refRoot = getenv('SWD_BGA_REF_ROOT') ?: '/mnt/d/cursor/game/scratch/7wd_ref/titanxxh_7wd';
$shimDir = '/tmp/swd_bga_4mode_php_' . getmyuid();
if (!is_dir($shimDir)) {
    mkdir($shimDir, 0775, true);
}

$localStoreSrc = file_get_contents($refRoot . '/local/php/LocalStore.php');
if ($localStoreSrc === false) {
    throw new RuntimeException('Cannot read LocalStore.php');
}
$patchedStore = str_replace(
    [
        "|| (\$data['globals']['option_pantheon'] ?? null) !== 1",
        "|| (\$data['globals']['option_agora'] ?? null) !== 1",
        "if (self::stateId() === 1) {",
    ],
    [
        "|| !in_array(\$data['globals']['option_pantheon'] ?? null, [0, 1], true)",
        "|| !in_array(\$data['globals']['option_agora'] ?? null, [0, 1], true)",
        "if (self::stateId() === 1) {\n            if (\$deckName === 'building' && \$location === 'guilds') { \$location = 'grandtemples'; }",
    ],
    $localStoreSrc
);
$storePath = $shimDir . '/LocalStore.php';
if (!file_exists($storePath) || file_get_contents($storePath) !== $patchedStore) {
    $tmpS = $storePath . '.' . getmypid(); file_put_contents($tmpS, $patchedStore); @rename($tmpS, $storePath);
}
$fwSrc = file_get_contents($refRoot . '/local/php/BgaFramework.php');
if ($fwSrc === false) {
    throw new RuntimeException('Cannot read BgaFramework.php');
}
$fwSrc = str_replace('dirname(__DIR__, 2)', var_export($refRoot, true), $fwSrc);
$fwPath = $shimDir . '/BgaFramework.php';
if (!file_exists($fwPath) || file_get_contents($fwPath) !== $fwSrc) {
    $tmpF = $fwPath . '.' . getmypid(); file_put_contents($tmpF, $fwSrc); @rename($tmpF, $fwPath);
}

require_once $fwPath;
chdir($refRoot);
require_once 'sevenwondersduel.game.php';
$senateSrc = str_replace("\r\n", "\n", (string) file_get_contents($refRoot . '/modules/php/Senate.php'));
$senateTarget1 = <<<'PHP'
        $newControllerTo = self::getControllingPlayer($chamberTo, $senateAction);

        $payment1 = self::handlePossibleControlChange($oldControllerFrom, $newControllerFrom, $chamberFrom, $senateAction);
        $payment2 = self::handlePossibleControlChange($oldControllerTo, $newControllerTo, $chamberTo, $senateAction);
PHP;
$senateRepl1 = <<<'PHP'
        $newControllerTo = self::getControllingPlayer($chamberTo, $senateAction);
        $revealed = self::revealDecrees($chamberTo, $senateAction);

        $payment1 = self::handlePossibleControlChange($oldControllerFrom, $newControllerFrom, $chamberFrom, $senateAction);
        $payment2 = self::handlePossibleControlChange($oldControllerTo, $newControllerTo, $chamberTo, $senateAction, $revealed);
        if (in_array(9, $revealed) && $oldControllerTo == $newControllerTo && $newControllerTo) {
            $payment2 = self::handleDecreeControlChange(9, $newControllerTo, $chamberTo, $senateAction);
        }
PHP;
$senateTarget2 = <<<'PHP'
        $decreeId = $card['id'];

        SevenWondersDuel::get()->decreeDeck->moveCard($decreeId, 'board', "{$chamberTo}2");

        $senateAction = new SenateAction(SenateAction::ACTION_MOVE_DECREE);
        $controllerFrom = self::getControllingPlayer($chamberFrom, $senateAction);
        $controllerTo = self::getControllingPlayer($chamberTo, $senateAction);
PHP;
$senateRepl2 = <<<'PHP'
        $decreeId = $card['id'];
        $wasRevealed = ((int)$card['type_arg'] !== 0);

        SevenWondersDuel::get()->decreeDeck->moveCard($decreeId, 'board', "{$chamberTo}2");

        $senateAction = new SenateAction(SenateAction::ACTION_MOVE_DECREE);
        $controllerFrom = self::getControllingPlayer($chamberFrom, $senateAction);
        $controllerTo = self::getControllingPlayer($chamberTo, $senateAction);
        if (!$wasRevealed) {
            self::DbQuery("UPDATE decree SET card_type_arg = 1 WHERE card_id = {$decreeId}");
            $senateAction->addDecreeReveal($chamberTo, "{$chamberTo}2", $decreeId);
        }
PHP;
$patchedSenate = preg_replace(
    '/\$militarySenateActions = \[\];\n        \/\/ The start and end controller is not the same.*?\n        return \$militarySenateActions;/s',
    <<<'PHP'
$militarySenateActions = [];
        $oldEff = $wasRevealed ? $controllerFrom : null;
        $newEff = $controllerTo;
        if ((int)$decreeId === 9 && $oldEff <> $newEff) {
            $decree = Decree::get(9);
            $steps = ($oldEff && $newEff) ? 2 : 1;
            $gained = $newEff ? ($newEff == $player) : ($oldEff != $player);
            $decree->setMilitary($steps);
            $payment = $decree->controlChanged($gained);
            $decree->setMilitary(1);
            if ($payment && count($payment->militarySenateActions) > 0) {
                $militarySenateActions = array_merge($militarySenateActions, $payment->militarySenateActions);
            }
        }
        return $militarySenateActions;
PHP,
    str_replace([$senateTarget1, $senateTarget2], [$senateRepl1, $senateRepl2], $senateSrc),
    1,
    $senateRegexCount
);
if ($patchedSenate === null || $senateRegexCount !== 1 || strpos($patchedSenate, '$wasRevealed') === false || strpos($patchedSenate, 'revealDecrees($chamberTo') === false) {
    throw new RuntimeException('Failed to patch Senate.php shim');
}
$senatePath = $shimDir . '/Senate.php';
if (!file_exists($senatePath) || file_get_contents($senatePath) !== $patchedSenate) {
    $tmpSen = $senatePath . '.' . getmypid(); file_put_contents($tmpSen, $patchedSenate); @rename($tmpSen, $senatePath);
}
require_once $senatePath;
require_once 'sevenwondersduel.action.php';

final class Swd4ModeGame extends SevenWondersDuel
{
    public function actionPlaceMinervaToken($position)
    {
        if ((int) $position < -9 || (int) $position > 9 || (int) $position === (int) $this->getGameStateValue(self::VALUE_CONFLICT_PAWN_POSITION)) {
            throw new \BgaUserException("You can't place the Minerva pawn on the same space as the Conflict pawn.");
        }
        parent::actionPlaceMinervaToken($position);
    }

    public function setup4Mode(array $players, int $pantheon, int $agora): void
    {
        $this->setGameStateValue(self::OPTION_PANTHEON, $pantheon);
        $this->setGameStateValue(self::OPTION_PANTHEON_WONDERS, 0);
        $this->setGameStateValue(self::OPTION_PANTHEON_PROGRESS_TOKENS, 0);
        $this->setGameStateValue(self::OPTION_AGORA, $agora);
        $this->setGameStateValue(self::OPTION_AGORA_WONDERS, 0);
        $this->setGameStateValue(self::OPTION_AGORA_PROGRESS_TOKENS, 0);
        $this->setupNewGame($players, [105 => $pantheon, 110 => $agora]);
    }

    public function gamedatasNow(): array
    {
        $gd = $this->getAllDatas();
        $gd['gamestate'] = $this->gamestate->state();
        return $gd;
    }

    public function refereeStateNow(): array
    {
        $res = [];
        foreach ([1, 2] as $pid) {
            $p = \SWD\Player::get($pid);
            $res[] = [
                'produced_resources' => array_map(
                    fn ($r) => $p->resourceCount($r),
                    [CLAY, WOOD, STONE, GLASS, PAPYRUS]
                ),
                'science_symbols' => $p->getScientificSymbolCount(),
                'score_categories' => array_map(
                    fn ($c) => (int) $p->getValue("player_score_{$c}"),
                    ['blue', 'green', 'yellow', 'purple', 'divinities', 'wonders', 'progresstokens', 'coins', 'military', 'senate']
                ),
                'score_total' => (int) $p->getScore(),
            ];
        }
        return $res;
    }

    public function paymentOptionsNow(string $action, array $data): array
    {
        $player = \SWD\Player::getActive();
        APP_GameAction::setRequestData($data);
        $item = $action === 'actionConstructBuilding'
            ? \SWD\Building::get(APP_GameAction::getArg('buildingId', AT_posint, true))
            : \SWD\Wonder::get(APP_GameAction::getArg('wonderId', AT_posint, true));
        if ($action === 'actionConstructBuilding'
            && $this->gamestate->state()['name'] === self::STATE_CONSTRUCT_LAST_ROW_BUILDING_NAME
        ) {
            return [];
        }
        $candidates = [];
        foreach ([COINS, CLAY, WOOD, STONE, GLASS, PAPYRUS] as $symbol) {
            try {
                \SWD\PaymentPlan::forceDecreeIgnoredResource($symbol, $item, $player->id);
                $payment = $player->getPaymentPlan($item);
                $totalCost = $payment->totalCost();
                if ($totalCost > $player->getCoins(true)) {
                    continue;
                }
                $tradeCost = 0;
                foreach ($payment->steps as $step) {
                    if (!in_array($step->resource, [COINS, LINKED_BUILDING], true)) {
                        $tradeCost += $step->cost;
                    }
                }
                $candidates[] = ['symbol' => $symbol, 'totalCost' => $totalCost, 'tradeCost' => $tradeCost];
            } catch (BgaUserException) {
            } finally {
                \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
            }
        }
        if (count($candidates) < 2 || !$player->getOpponent()->hasProgressToken(3)) {
            return [];
        }
        $minimum = min(array_column($candidates, 'totalCost'));
        $tradeCosts = [];
        $result = [];
        foreach ($candidates as $c) {
            if ($c['totalCost'] === $minimum && !in_array($c['tradeCost'], $tradeCosts, true)) {
                $tradeCosts[] = $c['tradeCost'];
                $result[] = $c;
            }
        }
        return count($result) > 1 ? $result : [];
    }
}

final class Swd4ModeOracle
{
    private static ?ReflectionProperty $storeProp = null;
    private static ?array $byController = null;
    private static ?array $byCanonical = null;
    private static array $snapshot = [];
    private static ?array $pendingPayment = null;

    private static function storeProp(): ReflectionProperty
    {
        if (self::$storeProp === null) {
            self::$storeProp = new ReflectionProperty(LocalStore::class, 'data');
        }
        return self::$storeProp;
    }

    private static function fastRestore(array $snap): void
    {
        self::storeProp()->setValue(null, $snap);
        \SWD\Player::$instances = [];
        \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
    }

    private static function initRegistry(): void
    {
        if (self::$byController !== null) {
            return;
        }
        $schema = json_decode((string) file_get_contents('tools/ai/action_schema.json'), true, flags: JSON_THROW_ON_ERROR);
        $families = [];
        foreach ($schema['families'] as $f) {
            $families[$f['kind']] = $f;
        }
        $cc = (string) file_get_contents('cpp/generated/action_registry.cc');
        if (preg_match('/kActionStrings\{\{\R(.*?)\R\}\};/s', $cc, $reg) !== 1
            || preg_match_all('/^\s*("(?:[^"\\\\]|\\\\.)*"),\s*$/m', $reg[1], $enc) !== 4506
        ) {
            throw new RuntimeException('Cannot parse 4506 action registry');
        }
        self::$byController = [];
        self::$byCanonical = [];
        foreach ($enc[1] as $raw) {
            $canonical = json_decode($raw, true, flags: JSON_THROW_ON_ERROR);
            [$kind, $controller, $data] = self::decode($canonical, $families);
            $entry = ['key' => $canonical, 'kind' => $kind, 'action' => $controller, 'data' => $data];
            self::$byController[$controller][] = $entry;
            self::$byCanonical[$canonical] = $entry;
        }
    }

    private static function decode(string $canonical, array $families): array
    {
        if (!preg_match('/^([a-z][a-z0-9_]*)\((.*)\)$/D', $canonical, $m) || !isset($families[$m[1]])) {
            throw new RuntimeException("Bad canonical action: {$canonical}");
        }
        $f = $families[$m[1]];
        $fields = [];
        if ($m[2] !== '') {
            $start = 0;
            $depth = 0;
            $len = strlen($m[2]);
            for ($i = 0; $i < $len; $i++) {
                $ch = $m[2][$i];
                if ($ch === '[') $depth++;
                elseif ($ch === ']') $depth--;
                elseif ($ch === ',' && $depth === 0) {
                    $fields[] = substr($m[2], $start, $i - $start);
                    $start = $i + 1;
                }
            }
            $fields[] = substr($m[2], $start);
        }
        $data = [];
        foreach ($f['arguments'] as $idx => $arg) {
            $name = $arg['name'];
            $val = substr($fields[$idx], strlen($name) + 1);
            if ($val === '_' && ($arg['optional'] ?? false) === true) {
                continue;
            }
            if ($name === 'offeringTokenIds') {
                $data[$name] = substr($val, 1, -1);
            } else {
                $data[$name] = (int) $val;
            }
        }
        if ($f['kind'] === 'select_start_player') {
            $data['playerId'] += 1;
        }
        return [$f['kind'], $f['controller'], $data];
    }

    private static function matchesArgs(string $kind, array $data, array $state, int $activeId): bool
    {
        $args = $state['args'] ?? [];
        if ($kind === 'choose_divinity_from_deck') {
            return array_key_exists('divinityIdToTop', $data) === (count($args['divinities'] ?? []) > 2);
        }
        if (($state['name'] ?? null) !== 'playerTurn') {
            return true;
        }
        $avail = [];
        foreach ($args['draftpool']['cards'] ?? [] as $c) {
            if (($c['available'] ?? false) && isset($c['building'])) {
                $avail[$c['building']] = true;
            }
        }
        if ($kind === 'construct_building' || $kind === 'discard_building') {
            return isset($avail[$data['buildingId']]);
        }
        if ($kind === 'construct_wonder') {
            if (!isset($avail[$data['buildingId']])) return false;
            foreach ($args['wondersSituation'][$activeId] ?? [] as $w) {
                if (!$w['constructed'] && (int) $w['wonder'] === $data['wonderId']) return true;
            }
            return false;
        }
        if ($kind === 'prepare_conspiracy') {
            if (!isset($avail[$data['buildingId']])) return false;
            foreach ($args['_private']['myConspiracies'] ?? [] as $c) {
                if ((int) $c['id'] === $data['conspiracyId']) return true;
            }
            return false;
        }
        return true;
    }

    private static function computeLegal(array $snap, array $state): array
    {
        if (self::$pendingPayment !== null) {
            return self::$pendingPayment['options'];
        }
        $possible = $state['possibleactions'] ?? [];
        if ($possible === [] || ($snap['stateId'] ?? 99) === 99) {
            return [];
        }
        $activeId = (int) $snap['activePlayerId'];
        $valSnap = $snap;
        $valSnap['chance'] = [
            'mode' => 'random',
            'tape' => [],
            'cursor' => 0,
            'invocations' => $snap['chance']['invocations'] ?? [],
        ];
        $legal = [];
        foreach ($possible as $controllerName) {
            foreach (self::$byController[$controllerName] ?? [] as $cand) {
                if (!self::matchesArgs($cand['kind'], $cand['data'], $state, $activeId)) {
                    continue;
                }
                try {
                    self::fastRestore($valSnap);
                    LocalStore::setCurrentPlayerId($activeId);
                    $game = new Swd4ModeGame();
                    $game->gamestate->checkPossibleAction($cand['action']);
                    $ctrl = new action_sevenwondersduel();
                    APP_GameAction::setRequestData($cand['data']);
                    $ctrl->{$cand['action']}();
                    $legal[] = $cand['key'];
                } catch (Throwable) {
                }
            }
        }
        self::fastRestore($snap);
        sort($legal);
        return $legal;
    }

    private static function buildPayload(int $chanceCursor): array
    {
        $snap = self::$snapshot;
        $views = [];
        foreach ([1, 2] as $vid) {
            self::fastRestore($snap);
            LocalStore::setCurrentPlayerId($vid);
            $g = new Swd4ModeGame();
            $views[$vid] = $g->gamedatasNow();
        }
        $activeId = (int) ($snap['activePlayerId'] ?? 1);
        self::fastRestore($snap);
        LocalStore::setCurrentPlayerId($activeId);
        $game = new Swd4ModeGame();
        $referee = $game->refereeStateNow();
        $activeGd = $views[$activeId];
        $legal = self::computeLegal($snap, $activeGd['gamestate']);
        self::fastRestore($snap);
        return [
            'ok' => true,
            'chance_cursor' => LocalStore::chanceCursor(),
            'consumed_chance_events' => LocalStore::chanceEventsSince($chanceCursor),
            'legal_actions' => $legal,
            'pending_payment' => self::$pendingPayment !== null,
            'snapshot' => $snap,
            'referee_state' => $referee,
            'views' => [$views[1], $views[2]],
        ];
    }

    public static function handle(array $req): array
    {
        self::initRegistry();
        \SWD\Player::$instances = [];
        \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
        APP_GameAction::setRequestData([]);
        $type = $req['type'] ?? '';
        if ($type === 'init') {
            $seed = max(1, (int) ($req['seed'] ?? 1));
            $pantheon = (int) ($req['pantheon'] ?? 1);
            $agora = (int) ($req['agora'] ?? 1);
            self::$pendingPayment = null;
            LocalStore::reset($seed, 'record', []);
            $game = new Swd4ModeGame();
            $game->setup4Mode([
                1 => ['player_canal' => '', 'player_name' => 'Player 1', 'player_avatar' => ''],
                2 => ['player_canal' => '', 'player_name' => 'Player 2', 'player_avatar' => ''],
            ], $pantheon, $agora);
            $game->gamestate->nextState();
            LocalStore::setCurrentPlayerId(LocalStore::activePlayerId());
            self::$snapshot = LocalStore::export();
            return self::buildPayload(0);
        }
        if ($type === 'step') {
            $canonical = (string) $req['action'];
            $snap = self::$snapshot;
            $activeId = (int) $snap['activePlayerId'];
            self::fastRestore($snap);
            LocalStore::setCurrentPlayerId($activeId);
            $cursor = LocalStore::chanceCursor();
            $game = new Swd4ModeGame();

            if (self::$pendingPayment !== null) {
                $pp = self::$pendingPayment;
                if (!in_array($canonical, $pp['options'], true)) {
                    throw new RuntimeException("Illegal payment choice: {$canonical}");
                }
                $sym = substr($canonical, strlen('choose_payment_symbol('), -1);
                $entry = $pp['entry'];
                $item = $entry['action'] === 'actionConstructBuilding'
                    ? \SWD\Building::get($entry['data']['buildingId'])
                    : \SWD\Wonder::get($entry['data']['wonderId']);
                \SWD\PaymentPlan::forceDecreeIgnoredResource($sym, $item, $activeId);
                try {
                    $ctrl = new action_sevenwondersduel();
                    APP_GameAction::setRequestData($entry['data']);
                    $ctrl->{$entry['action']}();
                } finally {
                    \SWD\PaymentPlan::forceDecreeIgnoredResource(null);
                }
                self::$pendingPayment = null;
                self::$snapshot = LocalStore::export();
                return self::buildPayload($cursor);
            }

            $entry = self::$byCanonical[$canonical] ?? null;
            if ($entry === null) {
                throw new RuntimeException("Unknown action: {$canonical}");
            }
            if (in_array($entry['action'], ['actionConstructBuilding', 'actionConstructWonder'], true)) {
                $opts = $game->paymentOptionsNow($entry['action'], $entry['data']);
                if ($opts !== []) {
                    $optNames = array_map(fn ($o) => "choose_payment_symbol({$o['symbol']})", $opts);
                    sort($optNames);
                    self::$pendingPayment = ['entry' => $entry, 'options' => $optNames];
                    self::$snapshot = $snap;
                    return self::buildPayload($cursor);
                }
            }
            $game->gamestate->checkPossibleAction($entry['action']);
            $ctrl = new action_sevenwondersduel();
            APP_GameAction::setRequestData($entry['data']);
            $ctrl->{$entry['action']}();
            self::$snapshot = LocalStore::export();
            return self::buildPayload($cursor);
        }
        throw new InvalidArgumentException("Unknown request type: {$type}");
    }
}

while (($line = fgets(STDIN)) !== false) {
    $trimmed = trim($line);
    if ($trimmed === '') continue;
    try {
        $req = json_decode($trimmed, true, flags: JSON_THROW_ON_ERROR);
        $resp = Swd4ModeOracle::handle($req);
    } catch (Throwable $e) {
        $resp = ['ok' => false, 'error' => $e->getMessage(), 'trace' => $e->getTraceAsString()];
    }
    echo json_encode($resp, JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR) . "\n";
    flush();
}
