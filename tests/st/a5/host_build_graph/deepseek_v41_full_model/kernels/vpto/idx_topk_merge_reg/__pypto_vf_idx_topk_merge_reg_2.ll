; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32>, i32)

declare <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16>, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.ppack.z(<256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf_idx_topk_merge_reg_2(ptr addrspace(6) %0, i32 %1, i32 %2) #0 {
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 81920
  br label %5

5:                                                ; preds = %aivscope.latch, %3
  %6 = phi i64 [ %40, %aivscope.latch ], [ 0, %3 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %41

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = sext i32 %1 to i64
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %12 = call <256 x i1> @llvm.hivm.pset.b8(i32 8)
  %13 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %2, <256 x i1> %9, i32 1)
  br label %15

15:                                               ; preds = %18, %8
  %16 = phi i64 [ %38, %18 ], [ 0, %8 ]
  %17 = icmp slt i64 %16, %10
  br i1 %17, label %18, label %39

18:                                               ; preds = %15
  %19 = mul i64 %16, 64
  %20 = trunc i64 %19 to i32
  %21 = mul i64 %19, 2
  %22 = getelementptr i8, ptr addrspace(6) %0, i64 %21
  %23 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %22, i32 0, i32 14, i32 0)
  %24 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %20, i32 0)
  %25 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %4, i32 0, i32 0, i32 0)
  %26 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %4, i32 256, i32 0, i32 0)
  %27 = bitcast <128 x i16> %23 to <64 x i32>
  %28 = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %27, i16 8, <256 x i1> %9)
  %29 = bitcast <64 x i32> %28 to <256 x i8>
  %30 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %28, i32 0)
  %31 = call <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16> %30, i32 0)
  %32 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %24, <64 x i32> %14, <256 x i1> %9)
  %33 = call <256 x i1> @llvm.hivm.ppack.z(<256 x i1> %32, i32 0)
  %34 = call <256 x i1> @llvm.hivm.ppack.z(<256 x i1> %33, i32 0)
  %35 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %34, <256 x i1> %12, <256 x i1> %13)
  %36 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %25, <256 x i8> %31, <256 x i1> %35, i32 0)
  %37 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %26, <256 x i8> %31, <256 x i1> %35, i32 1)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %36, ptr addrspace(6) %4, i32 0, i32 1, i32 0, <256 x i1> %11)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %37, ptr addrspace(6) %4, i32 256, i32 1, i32 0, <256 x i1> %11)
  call void @llvm.hivm.mem.bar.vv.all()
  %38 = add i64 %16, 1
  br label %15

39:                                               ; preds = %15
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %39
  %40 = add i64 %6, 1
  br label %5, !llvm.loop !1

41:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
