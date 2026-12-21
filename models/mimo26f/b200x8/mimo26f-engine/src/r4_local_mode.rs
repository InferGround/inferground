//! Strict admission for the reviewed single-transaction local MoE root.
pub(crate) fn mode(value:Option<&str>)->crate::Result<bool>{
    match value{None|Some("0")=>Ok(false),Some("1")=>Ok(true),_=>Err(crate::Error::new("IG_MIMO26F_R4_LOCAL_MOE_ROOT must be 0 or 1"))}
}
pub(crate) fn requested()->crate::Result<bool>{
    let root=match std::env::var("IG_MIMO26F_R4_LOCAL_MOE_ROOT"){
        Ok(value)=>mode(Some(&value)),Err(std::env::VarError::NotPresent)=>mode(None),
        Err(_)=>Err(crate::Error::new("IG_MIMO26F_R4_LOCAL_MOE_ROOT must be Unicode 0 or 1")),
    }?;
    crate::r4_local_completion::requested_for(root)?;Ok(root)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit(enabled:bool,device:bool,parallel:bool,route:bool,unified:bool,resident:bool,
    legacy:bool,frames:bool,graphs:bool,segment:bool,cards:u32,active:usize,capacity:usize)->crate::Result<()>{
    if enabled&&(!device||!parallel||!route||!unified||!resident||legacy||!frames||!graphs||segment
        ||cards!=8||!matches!(active,1|8)||!matches!(capacity,3|32|64)){
        return Err(crate::Error::new("local MoE root requires the original resident fixed-route unified eight owners, frames, expert sources, matrix prefill and no segment graph"));
    }Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn strict_opt_in_and_every_admission_axis_preserve_the_default(){
        assert!(!mode(None).unwrap());assert!(!mode(Some("0")).unwrap());assert!(mode(Some("1")).unwrap());
        for bad in ["","true","2"," 1","1\n","+1"]{assert!(mode(Some(bad)).is_err());}
        for active in [1,8]{for capacity in [3,32,64]{admit(true,true,true,true,true,true,false,true,true,false,8,active,capacity).unwrap();}}
        for index in 0..9{
            let mut flags=[true,true,true,true,true,false,true,true,false];flags[index]=!flags[index];
            assert!(admit(true,flags[0],flags[1],flags[2],flags[3],flags[4],flags[5],flags[6],flags[7],flags[8],8,1,3).is_err());
        }
        for cards in [0,1,7,9]{assert!(admit(true,true,true,true,true,true,false,true,true,false,cards,1,3).is_err());}
        for active in [0,2,7,9]{assert!(admit(true,true,true,true,true,true,false,true,true,false,8,active,3).is_err());}
        for capacity in [0,1,2,4,31,65]{assert!(admit(true,true,true,true,true,true,false,true,true,false,8,1,capacity).is_err());}
        admit(false,false,false,false,false,false,true,false,false,true,0,0,0).unwrap();
    }
}
