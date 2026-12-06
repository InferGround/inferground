//! Per-walk shifted mHC state, matching resolved/deferred upstream ownership.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Ready(usize),
    Active { layer: usize, defer_tail: bool },
    Deferred(usize),
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub native_input: bool,
    pub defer_tail: bool,
}

pub(crate) struct Walk {
    enabled: bool,
    layers: usize,
    state: State,
}

impl Walk {
    pub fn new(requested: bool, tokens: usize, layers: usize) -> Self {
        Self { enabled: requested && tokens > 1, layers,
            state: if layers == 0 { State::Complete } else { State::Ready(0) } }
    }

    pub fn decode(layers: usize) -> Self {
        Self { enabled: true, layers,
            state: if layers == 0 { State::Complete } else { State::Ready(0) } }
    }

    pub fn begin(&mut self, layer: usize, current_engram: bool, next_engram: bool) -> Result<Plan, String> {
        let native_input = match self.state {
            State::Ready(next) if next == layer => false,
            State::Deferred(source) if source + 1 == layer && !current_engram => true,
            _ => return Err(format!("mega mHC boundary: invalid begin layer={layer}, state={:?}", self.state)),
        };
        if layer >= self.layers { return Err("mega mHC boundary: layer outside actual walk".into()); }
        let defer_tail = self.enabled && layer + 1 < self.layers && !next_engram;
        self.state = State::Active { layer, defer_tail };
        Ok(Plan { native_input, defer_tail })
    }

    pub fn finish(&mut self, layer: usize) -> Result<(), String> {
        match self.state {
            State::Active { layer: active, defer_tail } if active == layer => {
                self.state = if defer_tail { State::Deferred(layer) }
                    else if layer + 1 == self.layers { State::Complete }
                    else { State::Ready(layer + 1) };
                Ok(())
            }
            _ => Err(format!("mega mHC boundary: invalid finish layer={layer}, state={:?}", self.state)),
        }
    }

    pub fn complete(&self) -> Result<(), String> {
        if self.state == State::Complete { Ok(()) }
        else { Err(format!("mega mHC boundary: unfinished walk {:?}", self.state)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(layers: usize, requested: bool, tokens: usize) -> Vec<usize> {
        let engram = [1, 14];
        let mut walk = Walk::new(requested, tokens, layers);
        let mut resolved_posts = vec![0; layers];
        let mut active = Vec::new();
        for layer in 0..layers {
            let plan = walk.begin(layer, engram.contains(&layer), engram.contains(&(layer + 1))).unwrap();
            if plan.native_input {
                assert!(layer > 0 && !engram.contains(&layer));
                resolved_posts[layer - 1] += 1;
                active.push(layer);
            }
            if !plan.defer_tail { resolved_posts[layer] += 1; }
            if layer + 1 == layers || engram.contains(&(layer + 1)) { assert!(!plan.defer_tail); }
            walk.finish(layer).unwrap();
        }
        walk.complete().unwrap();
        assert_eq!(resolved_posts, vec![1; layers], "each post must execute exactly once");
        active
    }

    #[test]
    fn shifted_posts_cover_actual_walk_once_including_engram_and_truncated_tail() {
        assert_eq!(check(4, true, 16), vec![2, 3]);
        assert_eq!(check(2, true, 16), Vec::<usize>::new());
        let active = check(40, true, 512);
        assert!(!active.contains(&0) && !active.contains(&1) && !active.contains(&14));
        assert!(active.contains(&39));
        assert_eq!(active.len(), 37);
    }

    #[test]
    fn explicit_decode_matches_native_prefill_and_resolves_each_post_once() {
        for layers in 0..=40 {
            let mut decode=Walk::decode(layers);
            let mut reference=Walk::new(true,16,layers);
            let mut posts=vec![0;layers];
            for layer in 0..layers {
                let current=[1,14].contains(&layer);let next=[1,14].contains(&(layer+1));
                let plan=decode.begin(layer,current,next).unwrap();
                assert_eq!(plan,reference.begin(layer,current,next).unwrap());
                if plan.native_input { assert!(layer>0&&!current);posts[layer-1]+=1; }
                if !plan.defer_tail {posts[layer]+=1;}
                if next||layer+1==layers {assert!(!plan.defer_tail);}
                decode.finish(layer).unwrap();reference.finish(layer).unwrap();
            }
            decode.complete().unwrap();reference.complete().unwrap();assert_eq!(posts,vec![1;layers]);
        }
        let mut pending=Walk::decode(3);
        pending.begin(0,false,false).unwrap();pending.finish(0).unwrap();
        assert!(pending.begin(1,true,false).is_err());assert!(pending.complete().is_err());
        assert!(pending.begin(1,false,false).unwrap().native_input);
        assert!(pending.begin(1,false,false).is_err());assert!(pending.finish(2).is_err());
    }

    #[test]
    fn default_and_single_token_never_defer() {
        assert!(check(40, false, 512).is_empty());
        assert!(check(40, true, 1).is_empty());
        assert!(check(1, true, 1024).is_empty());
        assert!(check(0, true, 16).is_empty());
    }

    #[test]
    fn stale_double_or_wrong_layer_consumption_is_rejected() {
        let mut walk = Walk::new(true, 16, 4);
        assert!(walk.begin(1, false, false).is_err());
        walk.begin(0, false, true).unwrap();
        assert!(walk.begin(0, false, true).is_err());
        assert!(walk.complete().is_err());
        assert!(walk.finish(1).is_err());
        walk.finish(0).unwrap();
        assert!(walk.finish(0).is_err());
        walk.begin(1, true, false).unwrap();
        walk.finish(1).unwrap();
        assert!(walk.begin(3, false, false).is_err());
        assert!(walk.begin(2, true, false).is_err(), "deferred post cannot cross an Engram gate");
        assert!(walk.begin(2, false, false).unwrap().native_input);
    }
}
