; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vgather2.v300.v256u8(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare { <64 x i32>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16>, i32)

declare <64 x i32> @llvm.hivm.vcvtii.u162u32.x(<128 x i16>, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.ne.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_merge_inv_rope_quant_3_2(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i8, ptr addrspace(6) %0, i64 2048
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %40, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %41

6:                                                ; preds = %3
  %7 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %8 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %9 = getelementptr i32, ptr addrspace(6) %0, i64 0
  %10 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 5)
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 6)
  %13 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %8, i16 3, <256 x i1> %7)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %7, i32 1)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -2139062144, <256 x i1> %7, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %7, i32 1)
  br label %17

17:                                               ; preds = %21, %6
  %18 = phi i16 [ %38, %21 ], [ 0, %6 ]
  %19 = phi ptr addrspace(6) [ %37, %21 ], [ %9, %6 ]
  %20 = icmp slt i16 %18, 2
  br i1 %20, label %21, label %39

21:                                               ; preds = %17
  %22 = sext i16 %18 to i64
  %23 = mul i64 %22, 8
  %24 = getelementptr i8, ptr addrspace(6) %2, i64 %23
  %25 = bitcast <128 x i16> %10 to <64 x i32>
  %26 = call <128 x i16> @llvm.hivm.vgather2.v300.v256u8(ptr addrspace(6) %24, <64 x i32> %25, <256 x i1> %11)
  %27 = call { <64 x i32>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64i32(ptr addrspace(6) %19, i32 256, i32 0, i32 1)
  %28 = extractvalue { <64 x i32>, ptr addrspace(6) } %27, 0
  %29 = extractvalue { <64 x i32>, ptr addrspace(6) } %27, 1
  %30 = call <64 x i32> @llvm.hivm.vzunpack.v64i32(<128 x i16> %26, i32 0)
  %31 = bitcast <64 x i32> %30 to <128 x i16>
  %32 = call <64 x i32> @llvm.hivm.vcvtii.u162u32.x(<128 x i16> %31, <256 x i1> %12, i32 0)
  %33 = call <256 x i1> @llvm.hivm.vcmp.ne.u.z.v64i32(<64 x i32> %32, <64 x i32> %16, <256 x i1> %7)
  %34 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %14, <64 x i32> %15, <256 x i1> %33)
  %35 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %34, <64 x i32> %13)
  %36 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %28, <64 x i32> %35, <256 x i1> %7)
  %37 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %36, ptr addrspace(6) %19, i32 256, i32 2, i32 1, <256 x i1> %7)
  %38 = add i16 %18, 1
  br label %17

39:                                               ; preds = %17
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %39
  %40 = add i64 %4, 1
  br label %3, !llvm.loop !1

41:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
