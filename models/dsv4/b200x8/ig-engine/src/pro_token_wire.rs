//! Token ids inside the serving process's JSON packets to its workers: one string, four
//! characters of 6 bits a token (ids below 2^24), instead of a JSON number a token. A long
//! prompt then parses as one string, not as a tree of numbers. A list with an id the text
//! cannot hold goes as numbers, and a reader takes either form.
//!
//! A prompt goes to its owner once ([`SentPrompts`], [`OwnerPrompts`]): the owner keeps it from
//! the first lookup or match that names its request to the request's end there.
use std::collections::{HashMap, HashSet};

use serde::de::{Deserializer, Error, SeqAccess, Visitor};
use serde_json::{json, Value};

const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
/// The characters of one token.
const WIDTH: usize = 4;
const BAD: u8 = 0xff;

const VALUES: [u8; 256] = {
    let mut values = [BAD; 256];
    let mut digit = 0;
    while digit < 64 {
        values[DIGITS[digit] as usize] = digit as u8;
        digit += 1;
    }
    values
};

/// The wire form of `ids`.
pub fn pack(ids: &[i64]) -> Value {
    let mut text = Vec::with_capacity(ids.len() * WIDTH);
    for &id in ids {
        if !(0..1 << 24).contains(&id) {
            return json!(ids);
        }
        text.extend([18, 12, 6, 0].map(|shift| DIGITS[(id >> shift) as usize & 63]));
    }
    Value::String(String::from_utf8(text).expect("the digits are ASCII"))
}

fn unpack(text: &str) -> Result<Vec<u32>, String> {
    let (groups, []) = text.as_bytes().as_chunks::<WIDTH>() else {
        return Err(format!("packed token ids of {} characters", text.len()));
    };
    groups.iter().map(|digits| {
        let [a, b, c, d] = [0, 1, 2, 3].map(|at| VALUES[digits[at] as usize]);
        if (a | b | c | d) > 63 {
            return Err("packed token ids hold another character".to_string());
        }
        Ok(u32::from(a) << 18 | u32::from(b) << 12 | u32::from(c) << 6 | u32::from(d))
    }).collect()
}

struct Tokens<T>(std::marker::PhantomData<T>);

impl<'de, T: TryFrom<u32> + serde::Deserialize<'de>> Visitor<'de> for Tokens<T> {
    type Value = Vec<T>;

    fn expecting(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str("packed token ids or a list of them")
    }

    fn visit_str<E: Error>(self, text: &str) -> Result<Vec<T>, E> {
        unpack(text).map_err(E::custom)?.into_iter()
            .map(|id| T::try_from(id).map_err(|_| E::custom("token id out of range"))).collect()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut list: A) -> Result<Vec<T>, A::Error> {
        let mut ids = Vec::with_capacity(list.size_hint().unwrap_or(0));
        while let Some(id) = list.next_element()? {
            ids.push(id);
        }
        Ok(ids)
    }
}

/// `#[serde(deserialize_with)]`: token ids in either form.
pub fn tokens<'de, D, T>(from: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: TryFrom<u32> + serde::Deserialize<'de>,
{
    from.deserialize_any(Tokens(std::marker::PhantomData))
}

/// [`tokens`] of a field that may be absent (with `#[serde(default)]`).
pub fn some_tokens<'de, D, T>(from: D) -> Result<Option<Vec<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: TryFrom<u32> + serde::Deserialize<'de>,
{
    tokens(from).map(Some)
}

/// A request on the wire: its epoch and ordinal.
pub type Key = (u64, u64);

/// The front end's record of the prompts each owner has. It changes with every packet the way
/// the owner's [`OwnerPrompts`] does when it takes that packet.
#[derive(Default)]
pub struct SentPrompts(HashMap<usize, HashMap<Key, bool>>);

impl SentPrompts {
    /// The next lookup names `waiting`, `owner`'s whole waiting queue: which of their prompts go
    /// with it. The owner forgets an unmatched request the lookup does not name.
    pub fn look_up(&mut self, owner: usize, waiting: &[Key]) -> Vec<bool> {
        let held = self.0.entry(owner).or_default();
        let named: HashSet<Key> = waiting.iter().copied().collect();
        held.retain(|request, matched| *matched || named.contains(request));
        waiting.iter().map(|request| {
            let sends = !held.contains_key(request);
            held.entry(*request).or_insert(false);
            sends
        }).collect()
    }

    /// `owner` matches `request` next, and keeps it until [`Self::leave`]: whether its prompt
    /// goes with the match.
    pub fn match_request(&mut self, owner: usize, request: Key) -> bool {
        self.0.entry(owner).or_default().insert(request, true).is_none()
    }

    /// `request` leaves `owner` (its slot retires or its match is released): whether the owner
    /// had its prompt.
    pub fn leave(&mut self, owner: usize, request: Key) -> bool {
        self.0.get_mut(&owner).is_some_and(|held| held.remove(&request).is_some())
    }

    /// The prompts all owners hold.
    pub fn count(&self) -> usize {
        self.0.values().map(HashMap::len).sum()
    }
}

/// One request's prompt and cache namespace, as its owner keeps them.
#[derive(Debug, Default, PartialEq)]
pub struct Prompt {
    pub tokens: Vec<u32>,
    pub cache_salt: Option<String>,
    matched: bool,
}

/// The prompts one owner (a worker) holds, by request.
#[derive(Default)]
pub struct OwnerPrompts(HashMap<Key, Prompt>);

impl OwnerPrompts {
    fn take_in(&mut self, request: Key, cache_salt: Option<String>, tokens: Option<Vec<u32>>) -> Result<(), String> {
        if let Some(tokens) = tokens {
            self.0.insert(request, Prompt { tokens, cache_salt, matched: false });
        }
        if self.0.contains_key(&request) { Ok(()) } else { Err(format!("the prompt of request {request:?} never came")) }
    }

    /// One lookup of the whole waiting queue: keep the prompts that came with it, forget the
    /// unmatched requests it does not name, and give each named request's prompt in order.
    pub fn look_up(&mut self, waiting: Vec<(Key, Option<String>, Option<Vec<u32>>)>) -> Result<Vec<&Prompt>, String> {
        let named: Vec<Key> = waiting.iter().map(|(request, ..)| *request).collect();
        for (request, salt, tokens) in waiting {
            self.take_in(request, salt, tokens)?;
        }
        let keep: HashSet<Key> = named.iter().copied().collect();
        self.0.retain(|request, held| held.matched || keep.contains(request));
        Ok(named.iter().map(|request| &self.0[request]).collect())
    }

    /// `request` is matched now: its prompt, kept until [`Self::leave`].
    pub fn match_request(&mut self, request: Key, salt: Option<String>, tokens: Option<Vec<u32>>) -> Result<&Prompt, String> {
        self.take_in(request, salt, tokens)?;
        let held = self.0.get_mut(&request).expect("taken in");
        held.matched = true;
        Ok(held)
    }

    /// `request` leaves this owner; its prompt, when it had one.
    pub fn leave(&mut self, request: Key) -> Option<Prompt> {
        self.0.remove(&request)
    }

    /// A new slot epoch: no request is left.
    pub fn clear(&mut self) {
        self.0.clear();
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A finished request's committed tokens on their way to its owner's tree: the output tokens it
/// was fed, and its prompt only when the owner does not hold it.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinishedTokens {
    #[serde(deserialize_with = "tokens")]
    output: Vec<u32>,
    #[serde(default, deserialize_with = "some_tokens")]
    prompt: Option<Vec<u32>>,
    #[serde(default)]
    cache_salt: Option<String>,
}

impl FinishedTokens {
    /// The wire form; `prompt`: the prompt and namespace, for an owner that does not hold them.
    pub fn wire(output: &[i64], prompt: Option<(&[i64], &Value)>) -> Value {
        let mut wire = json!({"output": pack(output)});
        if let Some((ids, salt)) = prompt {
            wire["prompt"] = pack(ids);
            wire["cache_salt"] = salt.clone();
        }
        wire
    }

    /// The committed tokens (`prompt ++ output`), the prompt's length and the namespace; `held`:
    /// what the owner kept of the request.
    pub fn join(self, held: Option<Prompt>) -> Result<(Vec<u32>, usize, Option<String>), String> {
        let (mut tokens, salt) = match (self.prompt, held) {
            (Some(prompt), None) => (prompt, self.cache_salt),
            (None, Some(held)) => (held.tokens, held.cache_salt),
            (None, None) => return Err("a finished request's prompt never came".into()),
            (Some(_), Some(_)) => return Err("a finished request's prompt came twice".into()),
        };
        let prompt_len = tokens.len();
        tokens.extend(self.output);
        Ok((tokens, prompt_len, salt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The owner keeps a waiting request's prompt from the first lookup that names it to the
    /// first that does not, and a matched one's until it leaves; a prompt it never got is an
    /// error, not a miss.
    #[test]
    fn prompts_are_kept_while_the_lookups_name_them_or_a_match_holds_them() {
        let salt = |text: &str| Some(text.to_string());
        let mut owner = OwnerPrompts::default();
        let first = owner.look_up(vec![((1, 8), None, Some(vec![3])), ((1, 7), salt("tenant"), Some(vec![1, 2]))]).unwrap();
        assert_eq!(first.iter().map(|held| (held.cache_salt.as_deref(), &held.tokens[..])).collect::<Vec<_>>(),
                   [(None, &[3u32][..]), (Some("tenant"), &[1, 2][..])]);
        assert_eq!(owner.match_request((1, 8), None, None).unwrap().tokens, [3]);
        assert_eq!(owner.look_up(vec![((1, 7), None, None)]).unwrap()[0].tokens, [1, 2]);
        assert_eq!(owner.len(), 2, "8 is matched");
        assert!(owner.look_up(Vec::new()).unwrap().is_empty());
        assert_eq!(owner.len(), 1, "7 is no longer named");
        assert!(owner.look_up(vec![((1, 7), None, None)]).is_err());
        assert!(owner.match_request((1, 9), None, None).is_err());
        assert_eq!(owner.leave((1, 8)).unwrap().tokens, [3]);
        assert!(owner.leave((1, 8)).is_none() && owner.is_empty());
    }

    /// Whatever order requests wait, match, leave, come back and finish in, the owner has the
    /// prompt of every request a packet names without one, and joins the same finished tokens as
    /// if every packet carried them; nothing is left once every request has left.
    #[test]
    fn the_front_end_and_the_owner_agree_on_every_order() {
        let mut state = 88172645463325252u64;
        let mut roll = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        let prompt = |ordinal: u64| -> Vec<i64> { (0..ordinal as i64 % 5 + 1).map(|at| at + ordinal as i64).collect() };
        let wide = |ids: Vec<i64>| -> Vec<u32> { ids.into_iter().map(|id| id as u32).collect() };
        let (mut sent, mut owner) = (SentPrompts::default(), OwnerPrompts::default());
        let (mut waiting, mut matched): (Vec<u64>, Vec<u64>) = Default::default();
        let (mut next, mut resent, mut saved) = (0u64, 0, 0);
        for round in 0..20_000 {
            match roll(6) {
                0 if round < 19_000 => {
                    waiting.push(next);
                    next += 1;
                }
                1 => {
                    let keys: Vec<Key> = waiting.iter().map(|&ordinal| (1, ordinal)).collect();
                    let queries = sent.look_up(3, &keys).into_iter().zip(&waiting)
                        .map(|(sends, &ordinal)| ((1, ordinal), sends.then(|| ordinal.to_string()),
                                                  sends.then(|| wide(prompt(ordinal))))).collect();
                    let got = owner.look_up(queries).unwrap();
                    assert!(got.iter().zip(&waiting).all(|(held, &ordinal)| held.tokens == wide(prompt(ordinal))
                        && held.cache_salt == Some(ordinal.to_string())));
                }
                2 if !waiting.is_empty() => {
                    let ordinal = waiting.remove(roll(waiting.len()));
                    let sends = sent.match_request(3, (1, ordinal));
                    if sends { resent += 1 } else { saved += 1 }
                    let held = owner.match_request((1, ordinal), sends.then(|| ordinal.to_string()),
                                                   sends.then(|| wide(prompt(ordinal)))).unwrap();
                    assert_eq!(held.tokens, wide(prompt(ordinal)));
                    matched.push(ordinal);
                }
                // Cancelled while it waits: no packet says so.
                3 if waiting.len() > 4 => { waiting.remove(roll(waiting.len())); }
                // Retracted: it leaves its owner and waits again.
                4 if !matched.is_empty() => {
                    let ordinal = matched.remove(roll(matched.len()));
                    assert!(sent.leave(3, (1, ordinal)) && owner.leave((1, ordinal)).is_some());
                    waiting.push(ordinal);
                }
                // Finished; one in four was never matched (a whole prompt).
                5 if !matched.is_empty() => {
                    let ordinal = if roll(4) == 0 { next += 1; next - 1 } else { matched.remove(roll(matched.len())) };
                    let held = sent.leave(3, (1, ordinal));
                    let salt = json!(ordinal.to_string());
                    let ids = prompt(ordinal);
                    let wire = FinishedTokens::wire(&[9, 8], (!held).then_some((&ids[..], &salt)));
                    let finished: FinishedTokens = serde_json::from_str(&wire.to_string()).unwrap();
                    let (tokens, prompt_len, namespace) = finished.join(owner.leave((1, ordinal))).unwrap();
                    assert_eq!((&tokens[..prompt_len], &tokens[prompt_len..]), (&wide(ids)[..], &[9u32, 8][..]));
                    assert_eq!(namespace, Some(ordinal.to_string()));
                }
                _ => {}
            }
        }
        assert!(resent > 100 && saved > 100, "{resent} {saved}");
        for ordinal in matched {
            assert!(sent.leave(3, (1, ordinal)) && owner.leave((1, ordinal)).is_some());
        }
        assert!(sent.look_up(3, &[]).is_empty() && owner.look_up(Vec::new()).unwrap().is_empty());
        assert!(sent.count() == 0 && owner.is_empty());
    }

    #[derive(serde::Deserialize)]
    struct Packet {
        #[serde(deserialize_with = "tokens")]
        ids: Vec<u32>,
        #[serde(default, deserialize_with = "some_tokens")]
        more: Option<Vec<i32>>,
    }

    fn read(value: Value) -> Result<Packet, serde_json::Error> {
        serde_json::from_str(&value.to_string())
    }

    #[test]
    fn packed_tokens_come_back_as_they_went() {
        let ids: Vec<i64> = (0..5000).map(|at| (at * 7919 * 65537) % (1 << 24)).chain([0, 1, 63, 64, 129_279, (1 << 24) - 1]).collect();
        let wire = pack(&ids);
        assert_eq!(wire.as_str().unwrap().len(), ids.len() * 4);
        let packet = read(json!({"ids": wire, "more": pack(&[5, 6])})).unwrap();
        assert!(packet.ids.iter().map(|&id| i64::from(id)).eq(ids.iter().copied()));
        assert_eq!(packet.more, Some(vec![5, 6]));
        let empty = read(json!({"ids": pack(&[])})).unwrap();
        assert!(empty.ids.is_empty() && empty.more.is_none());
    }

    /// Ids the text cannot hold go as a list, and are refused or taken there as before.
    #[test]
    fn other_ids_go_as_a_list() {
        assert_eq!(pack(&[1, 1 << 24]), json!([1, 1 << 24]));
        assert_eq!(read(json!({"ids": pack(&[1, 1 << 24])})).unwrap().ids, [1, 1 << 24]);
        assert_eq!(pack(&[-1]), json!([-1]));
        assert!(read(json!({"ids": pack(&[-1])})).is_err());
    }

    #[test]
    fn a_damaged_text_is_refused() {
        for text in ["AAA", "AAAAA", "AA A", "AA\u{e9}"] {
            assert!(read(json!({"ids": text})).is_err(), "{text}");
        }
    }
}
