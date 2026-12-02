; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <256 x i8> @llvm.hivm.vdups.z.v256i8(i8, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8>, <256 x i8>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v256i8(<256 x i8>, <256 x i8>, <256 x i1>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__select_short_history_22(ptr addrspace(6) %0, i64 %1, i32 %2, i8 %3) #0 {
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 17152
  %6 = getelementptr i16, ptr addrspace(6) %0, i64 33536
  %7 = getelementptr i16, ptr addrspace(6) %0, i64 16384
  br label %8

8:                                                ; preds = %aivscope.latch, %4
  %9 = phi i64 [ %78, %aivscope.latch ], [ 0, %4 ]
  %10 = icmp slt i64 %9, 1
  br i1 %10, label %11, label %79

11:                                               ; preds = %8
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %13 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %14 = sext i32 %2 to i64
  %15 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %12, i32 1)
  %16 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %12, i32 1)
  %17 = call <256 x i8> @llvm.hivm.vdups.z.v256i8(i8 %3, <256 x i1> %13, i32 1)
  br label %18

18:                                               ; preds = %23, %11
  %19 = phi i64 [ %76, %23 ], [ 0, %11 ]
  %20 = phi <128 x i16> [ %74, %23 ], [ %15, %11 ]
  %21 = phi <128 x i16> [ %75, %23 ], [ %15, %11 ]
  %22 = icmp slt i64 %19, %1
  br i1 %22, label %23, label %77

23:                                               ; preds = %18
  %24 = mul i64 %19, 256
  %25 = add i64 %24, 128
  %26 = sub i64 %14, %24
  %27 = icmp slt i64 %26, 128
  %28 = select i1 %27, i64 %26, i64 128
  %29 = sub i64 %26, 128
  %30 = icmp slt i64 %29, 128
  %31 = select i1 %30, i64 %29, i64 128
  %32 = icmp sgt i64 %31, 0
  %33 = select i1 %32, i64 %31, i64 0
  %34 = trunc i64 %28 to i32
  %35 = icmp sgt i32 %34, 0
  %36 = select i1 %35, i32 %34, i32 0
  %37 = icmp ult i32 %36, 128
  %38 = select i1 %37, i32 %36, i32 128
  %39 = trunc i64 %33 to i32
  %40 = icmp sgt i32 %39, 0
  %41 = select i1 %40, i32 %39, i32 0
  %42 = icmp ult i32 %41, 128
  %43 = select i1 %42, i32 %41, i32 128
  %44 = mul i64 %24, 2
  %45 = getelementptr i8, ptr addrspace(6) %0, i64 %44
  %46 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %45, i32 0, i32 0, i32 0)
  %47 = mul i64 %25, 2
  %48 = getelementptr i8, ptr addrspace(6) %0, i64 %47
  %49 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %48, i32 0, i32 0, i32 0)
  %50 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 %38)
  %51 = extractvalue { <256 x i1>, i32 } %50, 0
  %52 = extractvalue { <256 x i1>, i32 } %50, 1
  %53 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 %43)
  %54 = extractvalue { <256 x i1>, i32 } %53, 0
  %55 = extractvalue { <256 x i1>, i32 } %53, 1
  %56 = bitcast <128 x i16> %46 to <64 x i32>
  %57 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %5, <64 x i32> %56, <256 x i1> %51)
  %58 = bitcast <128 x i16> %49 to <64 x i32>
  %59 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %5, <64 x i32> %58, <256 x i1> %54)
  %60 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %57, <128 x i16> %16, <256 x i1> %51)
  %61 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %59, <128 x i16> %16, <256 x i1> %54)
  %62 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %60, <128 x i16> %15, <256 x i1> %51)
  %63 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %61, <128 x i16> %15, <256 x i1> %54)
  call void @llvm.hivm.mem.bar.vld.vst()
  %64 = mul i64 %24, 2
  %65 = getelementptr i8, ptr addrspace(6) %6, i64 %64
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %62, ptr addrspace(6) %65, i32 0, i32 1, i32 0, <256 x i1> %12)
  call void @llvm.hivm.mem.bar.vst.vst()
  %66 = bitcast <128 x i16> %62 to <256 x i8>
  %67 = bitcast <128 x i16> %63 to <256 x i8>
  %68 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %66, <256 x i8> %67)
  %69 = extractvalue { <256 x i8>, <256 x i8> } %68, 0
  %70 = extractvalue { <256 x i8>, <256 x i8> } %68, 1
  %71 = mul i64 %25, 2
  %72 = getelementptr i8, ptr addrspace(6) %6, i64 %71
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %63, ptr addrspace(6) %72, i32 0, i32 1, i32 0, <256 x i1> %12)
  %73 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v256i8(<256 x i8> %70, <256 x i8> %17, <256 x i1> %13)
  %74 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %20, <256 x i8> %69, <256 x i1> %73, i32 0)
  %75 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %21, <256 x i8> %69, <256 x i1> %73, i32 1)
  call void @llvm.hivm.mem.bar.vv.all()
  %76 = add i64 %19, 1
  br label %18

77:                                               ; preds = %18
  call void @llvm.hivm.mem.bar.vv.all()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %20, ptr addrspace(6) %7, i32 0, i32 1, i32 0, <256 x i1> %12)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %21, ptr addrspace(6) %7, i32 256, i32 1, i32 0, <256 x i1> %12)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %77
  %78 = add i64 %9, 1
  br label %8, !llvm.loop !1

79:                                               ; preds = %8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
